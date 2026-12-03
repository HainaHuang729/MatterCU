"""Optional HDF5 dependency shared by storage operations."""


def require_h5py():
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("HDF5 storage requires h5py. Install mattercu[hdf5].") from exc
    return h5py
