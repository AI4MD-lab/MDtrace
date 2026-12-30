"""Atom identities, type labels and fixed cells shared by trajectory analyses."""

import numpy as np

from mdtrace.dsf.qpoints import validate_cell
from mdtrace.io import ATOM_IDS, CELLS, TIMES, TYPES, require_current_cache
from mdtrace.windows import WindowPlan


def _constant_type_ids(raw_types: np.ndarray, n_atoms: int) -> np.ndarray:
    """Validate that each atom keeps one trajectory type across all frames."""

    raw_types = np.asarray(raw_types)
    if raw_types.ndim == 1:
        type_ids = raw_types
    elif raw_types.ndim == 2:
        if raw_types.shape[0] == 0:
            raise ValueError("trajectory contains no atom type frames")
        type_ids = raw_types[0]
        if not np.all(raw_types == type_ids[None, :]):
            raise ValueError(
                "DSF requires each atom's trajectory type ID to remain "
                "constant across frames"
            )
    else:
        raise ValueError(
            "trajectory atom types must have shape (atom,) or (frame, atom)"
        )
    if type_ids.shape != (n_atoms,):
        raise ValueError(
            f"trajectory atom types have shape {type_ids.shape}, expected "
            f"({n_atoms},)"
        )
    return type_ids


def _atom_frame_order(raw_ids: np.ndarray, n_atoms: int, n_frames: int):
    """Align frame-dependent IDs to the first frame, keeping its atom order.

    A static ID array (or an unchanged order) needs no permutation. Without
    trajectory IDs the caller must assume a stable atom order across frames.
    """

    atom_ids = np.asarray(raw_ids)
    if atom_ids.shape not in {(n_atoms,), (n_frames, n_atoms)}:
        raise ValueError(
            "trajectory atom IDs must have shape (atom,) or (frame, atom) "
            "matching the positions"
        )
    if not np.all(np.isfinite(atom_ids)) or not np.all(atom_ids == np.floor(atom_ids)):
        raise ValueError("trajectory atom IDs must be finite integers")
    reference = atom_ids if atom_ids.ndim == 1 else atom_ids[0]
    reference_order = np.argsort(reference)
    sorted_reference = reference[reference_order]
    if np.any(sorted_reference[1:] == sorted_reference[:-1]):
        raise ValueError("trajectory atom IDs must be unique in each frame")
    if atom_ids.ndim == 1 or np.all(atom_ids == reference[None, :]):
        return None

    order = np.argsort(atom_ids, axis=1)
    if not np.all(np.take_along_axis(atom_ids, order, axis=1) == sorted_reference):
        raise ValueError("trajectory atom IDs must contain the same unique set in every frame")
    return order[:, np.argsort(reference_order)]


def _map_atom_labels(
    type_ids: np.ndarray,
    atom_types,
) -> tuple[np.ndarray, dict[object, str]]:
    """Map sorted trajectory type IDs to labels without count assumptions.

    GPUMD text caches number types by species' first appearance in the file.
    """

    if not atom_types:
        raise ValueError("atom_types is required for DSF computation")
    labels = [str(label) for label in atom_types]
    unique_ids = np.unique(type_ids)

    if len(labels) == len(unique_ids):
        mapping = {
            type_id.item() if hasattr(type_id, "item") else type_id: label
            for type_id, label in zip(unique_ids, labels)
        }
        per_atom = np.asarray(
            [mapping[value.item() if hasattr(value, "item") else value]
             for value in type_ids],
            dtype=str,
        )
        return per_atom, mapping

    # Retain the useful legacy form where one label is supplied per atom.
    if len(labels) == len(type_ids):
        per_atom = np.asarray(labels, dtype=str)
        mapping = {}
        for type_id in unique_ids:
            key = type_id.item() if hasattr(type_id, "item") else type_id
            assigned = np.unique(per_atom[type_ids == type_id])
            if len(assigned) != 1:
                raise ValueError(
                    f"trajectory type ID {key!r} maps to multiple atom_types: "
                    f"{assigned.tolist()}"
                )
            mapping[key] = str(assigned[0])
        return per_atom, mapping

    raise ValueError(
        f"atom_types contains {len(labels)} labels, but the trajectory has "
        f"{len(unique_ids)} unique type IDs and {len(type_ids)} atoms; "
        "provide one label per sorted unique type ID (recommended), or one "
        "label per atom"
    )


def _fixed_cell(trajectory, params, frames_used):
    supplied = getattr(params, "dsf_cell", None)
    if supplied is not None:
        supplied = validate_cell(supplied, "dsf_cell")
    if CELLS not in trajectory.info.fields:
        if supplied is None:
            raise ValueError("DSF requires a periodic simulation cell in the trajectory or dsf_cell")
        return supplied
    cells = trajectory.read_cells(slice(0, frames_used))
    reference = validate_cell(cells[0], "trajectory cell")
    if cells.shape != (frames_used, 3, 3) or not np.isfinite(cells).all():
        raise ValueError("trajectory cells must be finite and match the number of frames")
    if not np.allclose(cells, reference, rtol=0, atol=1e-5):
        raise ValueError("DSF currently requires a fixed simulation cell; variable-cell trajectories are unsupported")
    if supplied is not None and not np.allclose(supplied, reference, rtol=0, atol=1e-5):
        raise ValueError("dsf_cell does not match the simulation cell in the trajectory")
    return reference


class SpectrumFrames:
    """Read a single trajectory field in bounded batches aligned to frame zero."""

    def __init__(self, reader, params, field):
        require_current_cache(reader)
        if field not in reader.info.fields:
            raise ValueError(f"requested spectrum requires trajectory {field}")
        reader.require(field)
        self.reader = reader
        self.field = field
        self.atoms = reader.info.n_atoms
        self.plan = WindowPlan(params, reader.info.n_frames)
        self.batch = getattr(params, "netcdf_batch_size", 64)
        self.cell = _fixed_cell(reader, params, self.plan.used)
        if TIMES in reader.info.fields:
            self.plan.check_times(reader.read(TIMES, slice(0, self.plan.used)))
        self.ids = self.types = None
        if ATOM_IDS in reader.info.fields:
            self.ids = reader.read(ATOM_IDS, slice(0, 1)).reshape(-1)
            _atom_frame_order(self.ids, self.atoms, 1)
        labels = getattr(params, "atom_types", None)
        if labels or getattr(params, "dsf_partials", False):
            if TYPES not in reader.info.fields:
                raise ValueError("atom_types requires trajectory type IDs")
            self.types = _constant_type_ids(reader.read(TYPES, slice(0, 1)), self.atoms)
            if not labels:
                labels = [f"type_{i}" for i in np.unique(self.types)]
            self.labels, self.mapping = _map_atom_labels(self.types, labels)
        else:
            self.labels = np.full(self.atoms, "all")
            self.mapping = {}

    def __iter__(self):
        for start in range(0, self.plan.used, self.batch):
            frames = slice(start, min(start + self.batch, self.plan.used))
            values = self.reader.read(self.field, frames)
            if not np.isfinite(values).all():
                raise ValueError(f"nonfinite {self.field} in batch starting at frame {start}")
            order = None
            if self.ids is not None:
                ids = self.reader.read(ATOM_IDS, frames)
                if ids.ndim == 2 and not np.all(ids == self.ids):
                    # Prepend the reference so a reordered first frame of a batch
                    # is aligned to the trajectory, not to its own local order.
                    order = _atom_frame_order(np.vstack((self.ids, ids)), self.atoms, len(ids) + 1)[1:]
                    values = np.take_along_axis(values, order[:, :, None], axis=1)
            if self.types is not None:
                types = self.reader.read(TYPES, frames)
                if order is not None and types.ndim == 2:
                    types = np.take_along_axis(types, order, axis=1)
                if not np.all(types == self.types):
                    raise ValueError("atom types changed during the trajectory")
            yield frames, values
