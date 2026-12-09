"""
Reads eggs saved by quail 0.2.x

Up to version 0.2.2, quail saved eggs as HDF5 files written by the `deepdish`
library (on top of PyTables). This module reads those files with `h5py` (and
`hdf5plugin`, for files compressed with blosc), optional dependencies of quail
that make up its "legacy" extra::

    pip install "quail[legacy]"

They are imported when a file is read, not when quail is imported, and are
installed into the running Python environment at that point if they are
missing. To turn the installation off, call `quail.set_autoinstall(False)` or
set the environment variable QUAIL_AUTO_INSTALL=0: a missing package then
raises an ImportError that names the command above.

The functions below follow the loading rules of deepdish 0.3.7
(`deepdish.io.hdf5io`, I/O version 12) and the way PyTables 3 stores
attributes:

- a group whose title starts with ``dict:``, ``list:``, ``tuple:``,
  ``nonetype:``, ``SimpleNamespace:`` or ``sparse:`` holds a value of that
  kind; the items of a list or tuple are named ``i0``, ``i1``, ...
- small values (numbers, booleans and strings) are attributes of the group
  that holds them
- numpy arrays are datasets (unicode arrays as bytes, empty arrays as their
  shape), compressed when they hold more than 300 values
- a value that was saved twice is stored once, and a soft link points to it
- anything else was pickled by deepdish: lists and dictionaries too long for
  groups (256 items or more), dictionaries whose keys are not strings, object
  arrays, complex numbers and instances of other classes

Pickled values are only decoded when they hold plain data (numbers, strings,
lists, dictionaries, tuples, sets and numpy arrays; strings pickled under
Python 2 as `future.types.newstr` are read as plain strings, without the
`future` package). A pickle that refers to
any other class or function is never loaded: reading such a file raises a
ValueError instead, because loading it could run code stored in the file.

Numbers, booleans and strings are returned as Python values (deepdish returned
numpy scalars such as `numpy.int64` and `numpy.str_`), and a value that the
file stores once and links to from several places is returned as separate
copies.
"""
import io
import os
import pickle
import posixpath
import types

import numpy as np
import pandas as pd

from ._lazy import lazy_import

# first bytes of every HDF5 file
HDF5_SIGNATURE = b'\x89HDF\r\n\x1a\n'

_DEEPDISH_PREFIX = 'DEEPDISH_IO'
_DEEPDISH_UNPACK = _DEEPDISH_PREFIX + '_DEEPDISH_IO_UNPACK'
_DEEPDISH_ROOT_IS_SNS = _DEEPDISH_PREFIX + '_ROOT_IS_SNS'

# attributes that PyTables keeps for itself (tables.attributeset.SYS_ATTRS)
_SYS_ATTRS = frozenset([
    'CLASS', 'VERSION', 'TITLE', 'NROWS', 'EXTDIM', 'ENCODING',
    'PYTABLES_FORMAT_VERSION', 'FLAVOR', 'FILTERS', 'AUTO_INDEX', 'DIRTY',
    'NODE_TYPE', 'NODE_TYPE_VERSION', 'PSEUDOATOM'])

_EGG_FIELDS = ('pres', 'rec', 'dist_funcs', 'subjgroup', 'subjname',
               'listgroup', 'listname', 'date_created', 'meta')
_FEGG_FIELDS = ('data', 'analysis', 'list_length', 'n_lists', 'n_subjects',
                'position', 'date_created', 'meta')


def is_legacy_egg(path):
    """
    Tells whether a file is in the format quail 0.2.x saved eggs in (HDF5)

    Only the first 8 bytes of the file are read, and h5py is not needed.

    Parameters
    ----------
    path : str or path-like
        Location of the file

    Returns
    ----------
    legacy : bool
        True if the file starts with the HDF5 signature. False otherwise,
        including when there is no such file.

    """
    try:
        with open(path, 'rb') as f:
            return f.read(len(HDF5_SIGNATURE)) == HDF5_SIGNATURE
    except OSError:
        return False


def load_legacy_egg(path):
    """
    Loads an egg saved by quail 0.2.x

    Parameters
    ----------
    path : str or path-like
        Location of the egg file

    Returns
    ----------
    egg : quail.Egg
        The egg, built from the saved presented and recalled items, distance
        functions, groupings, creation date and meta data, the way quail 0.2.x
        built it: `Egg(**saved)`. Two things differ from what the file holds.
        Strings stored as bytes are decoded (eggs saved under Python 2, such
        as the example eggs of quail 0.2.2, hold all their strings as bytes).
        And each recalled item is a separate dictionary, where in the file it
        is the presented item itself. Distance functions are passed on as the
        strings that were saved.

    Raises
    ----------
    ImportError
        If h5py is not installed, or if the file is compressed with a filter
        (such as blosc, the default in quail 0.2.x) that needs hdf5plugin and
        hdf5plugin is not installed, and the missing package cannot be
        installed: installation on first use is turned off (see
        `quail.set_autoinstall`), or it failed
    ValueError
        If the file is not a quail 0.2.x egg, or holds a pickled object that
        cannot be loaded safely

    """
    from .egg import Egg

    saved = read_legacy_file(path)
    if not (isinstance(saved, dict) and 'pres' in saved and 'rec' in saved):
        if isinstance(saved, dict) and 'data' in saved and 'analysis' in saved:
            raise ValueError(repr(os.fspath(path)) + " is a quail 0.2.x fried "
                             "egg, not an egg: load it with load_legacy_fegg")
        raise ValueError(repr(os.fspath(path)) + " is an HDF5 file, but not a "
                         "quail 0.2.x egg (it holds " + _describe(saved) + ")")
    # eggs saved under Python 2 hold their strings as bytes
    fields = {k: _bytes_to_text(saved[k]) for k in _EGG_FIELDS if k in saved}
    # quail 0.2.x named the serial position feature 'temporal', as this
    # version does; a 'Temporal' key (the name in development versions of
    # quail 0.3.0) is converted
    if isinstance(fields['pres'], list) and isinstance(fields['rec'], list):
        from .helpers import convert_old_temporal
        dist_funcs = convert_old_temporal(fields['pres'], fields['rec'],
                                          fields.get('dist_funcs'))
        if 'dist_funcs' in fields:
            fields['dist_funcs'] = dist_funcs
    return Egg(**fields)


def load_legacy_fegg(path):
    """
    Loads a fried egg (analysis results) saved by quail 0.2.x

    The results table is read from the layout pandas gives a DataFrame in an
    HDF5 file ("fixed" format). Tables of numbers whose row and column labels
    are numbers or strings can be read, which covers what the analyses of
    quail 0.2.x returned; for any other table a ValueError explains how to get
    the results again.

    Parameters
    ----------
    path : str or path-like
        Location of the fried egg file

    Returns
    ----------
    fegg : quail.FriedEgg
        The fried egg

    Raises
    ----------
    ImportError
        If h5py (or hdf5plugin, when the file needs it) is not installed and
        cannot be installed: installation on first use is turned off (see
        `quail.set_autoinstall`), or it failed
    ValueError
        If the file is not a quail 0.2.x fried egg, or its results table is of
        a kind that cannot be read

    """
    from .egg import FriedEgg

    try:
        saved = read_legacy_file(path)
    except _UnsupportedTable as e:
        raise ValueError(
            repr(os.fspath(path)) + " is a fried egg saved by quail 0.2.x "
            "whose results table cannot be read by this version of quail (" +
            str(e) + "). To get the results again, load the egg they were "
            "computed from and re-run the analysis with its analyze "
            "method.") from e
    if not (isinstance(saved, dict) and 'data' in saved and 'analysis' in saved):
        if isinstance(saved, dict) and 'pres' in saved and 'rec' in saved:
            raise ValueError(repr(os.fspath(path)) + " is a quail 0.2.x egg, "
                             "not a fried egg: load it with load_legacy_egg")
        raise ValueError(repr(os.fspath(path)) + " is an HDF5 file, but not a "
                         "quail 0.2.x fried egg (it holds " + _describe(saved) + ")")
    return FriedEgg(**{k: saved[k] for k in _FEGG_FIELDS if k in saved})


def read_legacy_file(path):
    """
    Reads what a quail 0.2.x egg or fried egg file holds, as deepdish saved it

    Parameters
    ----------
    path : str or path-like
        Location of the file

    Returns
    ----------
    saved : dict
        For an egg: the keys 'pres', 'rec', 'dist_funcs', 'subjgroup',
        'subjname', 'listgroup', 'listname', 'date_created' and 'meta'. The
        keys of each dictionary come in the order deepdish returned them in:
        values stored as groups and arrays first, then the rest, each sorted
        by name. (Any other file saved with `deepdish.io.save` is read too,
        and need not hold a dictionary.)

    Raises
    ----------
    ImportError
        If h5py (or hdf5plugin, when the file needs it) is not installed and
        cannot be installed: installation on first use is turned off (see
        `quail.set_autoinstall`), or it failed
    ValueError
        If the file is not an HDF5 file, or holds something that cannot be
        read

    """
    path = os.fspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError("No such file: " + repr(path))
    if not is_legacy_egg(path):
        raise ValueError(repr(path) + " is not a quail 0.2.x egg: it is not "
                         "an HDF5 file")
    h5py = lazy_import('h5py', purpose='reading ' + repr(path) + ', which is '
                       'in the HDF5 format of quail 0.2.x eggs')

    try:
        with h5py.File(path, 'r') as h5file:
            data = _Reader(h5py, h5file, path).read()
    except OSError as e:
        raise ValueError(repr(path) + " could not be read as an HDF5 file: " +
                         str(e)) from e
    return _unshared(data, path)


class _UnsupportedTable(ValueError):
    """A pandas object of a kind that _Reader does not read"""


class _ForbiddenPickle(pickle.UnpicklingError):
    """A pickle that refers to a class or function that is not plain data"""


class _ForcePickle(object):
    """Stands in for deepdish.io.ForcePickle, a wrapper around a saved value"""


# the only names a pickle in a legacy file may refer to: constructors of plain
# data. Everything else (which could run code when loaded) is refused
_PICKLE_NAMES = {
    ('numpy.core.multiarray', '_reconstruct'): ('numpy._core.multiarray', '_reconstruct'),
    ('numpy._core.multiarray', '_reconstruct'): ('numpy._core.multiarray', '_reconstruct'),
    ('numpy.core.multiarray', 'scalar'): ('numpy._core.multiarray', 'scalar'),
    ('numpy._core.multiarray', 'scalar'): ('numpy._core.multiarray', 'scalar'),
    ('numpy.core.numeric', '_frombuffer'): ('numpy._core.numeric', '_frombuffer'),
    ('numpy._core.numeric', '_frombuffer'): ('numpy._core.numeric', '_frombuffer'),
    ('numpy', 'ndarray'): ('numpy', 'ndarray'),
    ('numpy', 'dtype'): ('numpy', 'dtype'),
    ('_codecs', 'encode'): ('_codecs', 'encode'),
    ('collections', 'OrderedDict'): ('collections', 'OrderedDict'),
}
for _name in ('complex', 'set', 'frozenset', 'bytearray', 'slice', 'range'):
    _PICKLE_NAMES[('builtins', _name)] = ('builtins', _name)
    _PICKLE_NAMES[('__builtin__', _name)] = ('builtins', _name)
del _name
# Python 2's name for str (the base class in pickles of future's newstr)
_PICKLE_NAMES[('__builtin__', 'unicode')] = ('builtins', 'str')


class _FutureNewstr(str):
    """
    Stands in for `future.types.newstr`, the Python 3-style str that the
    `future` package gave Python 2

    Eggs saved under Python 2 with `future` installed (such as those of the
    FRFR experiments) hold some strings as pickles of newstr. Protocol 0 and
    1 pickles rebuild one with `copy_reg._reconstructor(newstr, unicode,
    text)` (see `_reconstruct`); protocol 2 pickles with
    `newstr.__new__(newstr, *newstr.__getnewargs__())`, where the arguments
    are `(text,)`. Either way the result is the plain str `text`, and the
    `future` package is not imported.
    """

    def __new__(cls, *args):
        if len(args) != 1 or not isinstance(args[0], (str, bytes)):
            raise pickle.UnpicklingError(
                "future.types.newstr pickled with " + repr(args)[:100] +
                " instead of a single string")
        text = args[0]
        return text.decode('latin1') if isinstance(text, bytes) else str(text)


# the classes of the future package that a pickle may refer to, each with the
# builtin type it subclasses. No others are loaded
_FUTURE_TYPES = {
    ('future.types.newstr', 'newstr'): _FutureNewstr,
}


def _reconstruct(cls, base, state):
    """
    Safe stand-in for Python 2's `copy_reg._reconstructor(cls, base, state)`,
    which returns `base.__new__(cls, state)`: only rebuilds the future types
    in `_FUTURE_TYPES` from the builtin type each subclasses
    """
    if cls not in _FUTURE_TYPES.values() or base is not str:
        raise pickle.UnpicklingError(
            "copy_reg._reconstructor is only loaded for future.types.newstr "
            "(called with " + repr(cls)[:100] + ", " + repr(base)[:100] + ")")
    return cls(state)


class _DataUnpickler(pickle.Unpickler):
    """Unpickles plain data only"""

    def find_class(self, module, name):
        if (module, name) == ('deepdish.io.hdf5io', 'ForcePickle'):
            return _ForcePickle
        if (module, name) in _FUTURE_TYPES:
            return _FUTURE_TYPES[(module, name)]
        if (module, name) in (('copy_reg', '_reconstructor'),
                              ('copyreg', '_reconstructor')):
            return _reconstruct
        try:
            module, name = _PICKLE_NAMES[(module, name)]
        except KeyError:
            raise _ForbiddenPickle(module + '.' + name) from None
        return super().find_class(module, name)


def _unpickle_data(raw):
    try:
        value = _DataUnpickler(io.BytesIO(raw)).load()
    except UnicodeDecodeError:
        # strings pickled by Python 2
        value = _DataUnpickler(io.BytesIO(raw), encoding='latin1').load()
    if isinstance(value, _ForcePickle):
        value = value.obj
    return value


def _native(value):
    """Turns a numpy scalar into the matching Python value"""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray) and value.ndim == 0 and value.dtype == object:
        return value[()]
    return value


def _text(value):
    """Decodes a string attribute that PyTables or pandas wrote for itself"""
    if isinstance(value, bytes):
        return value.decode('utf-8')
    return '' if value is None else str(value)


def _describe(saved):
    if isinstance(saved, dict):
        return "a dictionary with the keys " + str(sorted(str(k) for k in saved))
    return "a " + type(saved).__name__


def _bytes_to_text(obj):
    """Decodes the bytes in nested lists, tuples and dictionaries (as UTF-8)"""
    if isinstance(obj, bytes):
        try:
            return obj.decode('utf-8')
        except UnicodeDecodeError:
            return obj
    if isinstance(obj, dict):
        return {k: _bytes_to_text(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_bytes_to_text(v) for v in obj)
    return obj


def _unshared(obj, path, _open=None):
    """
    Copies the lists, dictionaries, tuples and arrays in obj, so that no two
    places hold the same object

    deepdish gives a value that was saved twice back as one shared object (in
    an egg: every recalled item is the presented item itself), so changing it
    in one place would change it everywhere.
    """
    if not isinstance(obj, (dict, list, tuple, types.SimpleNamespace, np.ndarray)):
        return obj
    if isinstance(obj, np.ndarray):
        return obj.copy()
    _open = set() if _open is None else _open
    if id(obj) in _open:
        raise ValueError(repr(path) + " cannot be read: it holds a list or "
                         "dictionary that contains itself")
    _open.add(id(obj))
    try:
        if isinstance(obj, dict):
            return {k: _unshared(v, path, _open) for k, v in obj.items()}
        if isinstance(obj, types.SimpleNamespace):
            return types.SimpleNamespace(**{k: _unshared(v, path, _open)
                                            for k, v in vars(obj).items()})
        return type(obj)(_unshared(v, path, _open) for v in obj)
    finally:
        _open.discard(id(obj))


class _Reader(object):
    """Reads an open deepdish file. A port of deepdish.io.load to h5py"""

    def __init__(self, h5py, h5file, path):
        self.h5py = h5py
        self.file = h5file
        self.path = path
        # values already read, by their place in the file: this is what
        # resolves soft links (and links that form a loop)
        self.loaded = {}
        self.plugins_loaded = False

    def read(self):
        root = self.file['/']
        unpack = False
        if _DEEPDISH_UNPACK in root.attrs:
            unpack = bool(root.attrs[_DEEPDISH_UNPACK])
        data = self._group(root, '/')
        self.loaded['/'] = data
        # a value that was not a dictionary was saved as {'data': value}
        if unpack and isinstance(data, dict) and len(data) == 1:
            data = next(iter(data.values()))
        return data

    def _error(self, where, problem):
        return ValueError(repr(self.path) + " cannot be read: " + repr(where) +
                          " " + problem)

    # -- links -------------------------------------------------------------

    def _child(self, group, name):
        h5py = self.h5py
        link = group.get(name, getlink=True)
        if isinstance(link, h5py.SoftLink):
            # an object that deepdish had already saved somewhere else
            where = link.path
            if not where.startswith('/'):
                where = posixpath.normpath(posixpath.join(group.name, where))
        elif isinstance(link, h5py.ExternalLink):
            raise self._error(posixpath.join(group.name, name),
                              "is a link to another file")
        else:
            where = posixpath.join(group.name, name)
        if where in self.loaded:
            return self.loaded[where]
        try:
            node = self.file[where]
        except KeyError:
            raise self._error(posixpath.join(group.name, name), "is a link to " +
                              repr(where) + ", which does not exist") from None
        if isinstance(node, h5py.Group):
            value = self._group(node, where)
        elif isinstance(node, h5py.Dataset):
            value = self._dataset(node)
        else:
            raise self._error(where, "is neither a group nor a dataset")
        self.loaded[where] = value
        return value

    # -- groups: dictionaries, lists, tuples, None, ... ----------------------

    def _group(self, group, where):
        attrs = group.attrs
        title = _text(self._attr(group, 'TITLE')) if 'TITLE' in attrs else ''
        if 'pandas_type' in attrs and 'pandas_version' in attrs:
            return self._pandas(group)
        if title.startswith('nonetype:'):
            return None
        if title.startswith('sparse:'):
            return self._sparse(group)

        is_list = title.startswith('list:')
        is_tuple = title.startswith('tuple:')
        if title.startswith('SimpleNamespace:') or _DEEPDISH_ROOT_IS_SNS in attrs:
            value = types.SimpleNamespace()
            items = vars(value)
        elif is_list:
            value = []
            items = {}
        else:
            value = items = {}
        # known before its contents are read, in case they link back to it
        self.loaded[where] = value

        # groups, arrays and links first, then attributes, each sorted by
        # name: the order PyTables lists them in, and so the order of the
        # keys of every dictionary deepdish loads
        for name in sorted(group):
            child = self._child(group, name)
            if name.startswith('__pair'):
                items[child['key']] = child['value']
            else:
                items[name] = child
        for name in sorted(attrs):
            if (name.startswith(_DEEPDISH_PREFIX) or name in _SYS_ATTRS or
                    name.startswith('FIELD_')):
                continue
            items[name] = self._attr(group, name)

        if is_list or is_tuple:
            try:
                n = int(title.split(':', 1)[1])
                entries = [items['i%d' % i] for i in range(n)]
            except (ValueError, KeyError):
                raise self._error(where, "is a damaged list (titled " +
                                  repr(title) + ")") from None
            if is_tuple:
                return tuple(entries)
            value.extend(entries)
        return value

    def _sparse(self, group):
        from scipy import sparse

        fmt = _text(self._attr(group, 'format'))
        shape = tuple(int(n) for n in self._child(group, 'shape'))
        if fmt in ('csr', 'csc', 'bsr'):
            cls = {'csr': sparse.csr_matrix, 'csc': sparse.csc_matrix,
                   'bsr': sparse.bsr_matrix}[fmt]
            matrix = cls((self._child(group, 'data'), self._child(group, 'indices'),
                          self._child(group, 'indptr')), shape=shape)
        elif fmt == 'dia':
            matrix = sparse.dia_matrix((self._child(group, 'data'),
                                        self._child(group, 'offsets')), shape=shape)
        elif fmt == 'coo':
            matrix = sparse.coo_matrix(
                (self._child(group, 'data'),
                 (self._child(group, 'row'), self._child(group, 'col'))), shape=shape)
        else:
            raise self._error(group.name, "is a sparse matrix of an unknown "
                              "kind: " + repr(fmt))
        if 'maxprint' in group.attrs:
            matrix.maxprint = self._attr(group, 'maxprint')
        return matrix

    # -- attributes: numbers, booleans and strings ---------------------------

    def _attr(self, node, name):
        h5py = self.h5py
        kind = h5py.h5a.open(node.id, name.encode('utf-8')).get_type()
        value = node.attrs[name]
        if isinstance(kind, h5py.h5t.TypeStringID):
            # PyTables writes a str as UTF-8 and bytes as ASCII
            utf8 = kind.get_cset() == h5py.h5t.CSET_UTF8
            if isinstance(value, h5py.Empty):
                return '' if utf8 else b''
            if isinstance(value, np.ndarray):
                return value
            if isinstance(value, str):
                return value
            raw = bytes(value)
            if utf8:
                return raw.decode('utf-8')
            if raw.endswith(b'.') and raw not in (b'0', b'0.'):
                # what PyTables cannot store as it is, it pickles into the
                # attribute (deepdish relies on this for integers too big for
                # 64 bits). Like PyTables, take bytes that end with a full
                # stop for a pickle, and for themselves if they are not one
                try:
                    return _native(_unpickle_data(raw))
                except _ForbiddenPickle as e:
                    raise self._forbidden(posixpath.join(node.name, name), e) from None
                except Exception:
                    return raw
            return raw
        if isinstance(value, h5py.Empty):
            return None
        if isinstance(kind, h5py.h5t.TypeBitfieldID):
            # how PyTables stores booleans
            value = value.astype(bool) if isinstance(value, np.ndarray) else bool(value)
        return _native(value)

    def _forbidden(self, where, error):
        return self._error(
            where, "is a pickled Python object that refers to " + str(error) +
            ". Only pickles of plain data (numbers, strings, lists, "
            "dictionaries, tuples, sets and numpy arrays) are loaded from "
            "quail 0.2.x files, since loading any other pickle could run "
            "code stored in the file. To convert this file, load it with "
            "quail 0.2.2, replace that object (it is usually in the egg's "
            "meta data) with plain data and save the egg again.")

    # -- datasets: arrays and pickled objects --------------------------------

    def _dataset(self, dataset):
        h5py = self.h5py
        attrs = dataset.attrs
        # A dataset can point at bytes stored outside this file (external
        # storage) or at other files' datasets (a virtual dataset). deepdish
        # never writes either, and reading one would pull the contents of
        # another file on this machine into the egg, so refuse both.
        if dataset.is_virtual or dataset.id.get_create_plist().get_external_count() > 0:
            raise self._error(dataset.name, "stores its values outside this file")
        self._check_filters(dataset)

        pseudoatom = _text(self._attr(dataset, 'PSEUDOATOM')) if 'PSEUDOATOM' in attrs else ''
        if h5py.check_vlen_dtype(dataset.dtype) is not None and pseudoatom == 'object':
            # a PyTables VLArray of pickled objects: deepdish stores what it
            # cannot save in any other way as the only row of one
            values = []
            for row in dataset[:]:
                try:
                    values.append(_unpickle_data(np.asarray(row, dtype=np.uint8).tobytes()))
                except _ForbiddenPickle as e:
                    raise self._forbidden(dataset.name, e) from None
                except Exception as e:
                    raise self._error(dataset.name, "is a pickled Python object "
                                      "that could not be read (" + type(e).__name__ +
                                      ": " + str(e) + ")") from e
            return values[0] if dataset.shape == (1,) else values

        if 'zeroarray_dtype' in attrs:
            # an array without any values: only its shape is stored
            dtype = _text(self._attr(dataset, 'zeroarray_dtype'))
            return np.zeros(tuple(int(n) for n in dataset[...]), dtype=dtype)

        data = dataset[()]
        if isinstance(data, h5py.Empty):
            return None
        if isinstance(dataset.id.get_type(), h5py.h5t.TypeBitfieldID):
            # how PyTables stores booleans
            data = np.asarray(data).astype(bool)
        if dataset.shape == ():
            return _native(data)
        if 'strtype' in attrs:
            strtype = _text(self._attr(dataset, 'strtype'))
            itemsize = int(self._attr(dataset, 'itemsize'))
            if strtype == 'unicode':
                # unicode arrays are stored as their bytes (4 per character)
                return np.ascontiguousarray(data).view('U%d' % itemsize)
            if strtype == 'ascii':
                return np.ascontiguousarray(data).view('S%d' % itemsize)
        return data

    def _check_filters(self, dataset):
        """Makes sure the filters a dataset is compressed with can be decoded"""
        h5py = self.h5py
        plist = dataset.id.get_create_plist()
        for i in range(plist.get_nfilters()):
            code, _, _, name = plist.get_filter(i)
            if h5py.h5z.filter_avail(code):
                continue
            name = name.decode('utf-8', 'replace') if isinstance(name, bytes) else str(name)
            if not self.plugins_loaded:
                # importing hdf5plugin registers its filters (blosc, the
                # default compression of quail 0.2.x, among them) with HDF5
                lazy_import('hdf5plugin', purpose='reading ' + repr(self.path) +
                            ', which holds data compressed with the ' +
                            repr(name) + ' filter that h5py cannot decode '
                            'on its own')
                self.plugins_loaded = True
            if not h5py.h5z.filter_avail(code):
                raise self._error(dataset.name, "is compressed with the " + repr(name) +
                                  " filter (HDF5 filter " + str(code) + "), which "
                                  "neither h5py nor hdf5plugin can decode")

    # -- pandas objects (the results table of a fried egg) -------------------

    def _pandas(self, group):
        """
        Reads a DataFrame of numbers from the "fixed" format of pandas: the
        column labels are in axis0 and the row labels in axis1 (the levels and
        codes of a MultiIndex in axis1_level<i> and axis1_label<i>); the
        values are in one block<i>_values array for each data type, whose
        columns are named in block<i>_items.
        """
        def unsupported(what):
            return _UnsupportedTable(repr(group.name) + " " + what)

        def attr(node, name, default=None):
            return self._attr(node, name) if name in node.attrs else default

        def index(node):
            kind = _text(attr(node, 'kind'))
            values = self._dataset(node)
            if kind == 'string':
                encoding = _text(attr(group, 'encoding', 'UTF-8'))
                values = [v.decode(encoding) for v in values]
            elif kind not in ('integer', 'float'):
                raise unsupported("has labels of the kind " + repr(kind))
            name = attr(node, 'name')
            return pd.Index(values, name=_text(name) if isinstance(name, bytes) else name)

        def axis(prefix):
            variety = _text(attr(group, prefix + '_variety', 'regular'))
            if variety == 'regular':
                return index(group[prefix])
            if variety != 'multi':
                raise unsupported("has an index of the variety " + repr(variety))
            n = int(attr(group, prefix + '_nlevels'))
            levels = [index(group['%s_level%d' % (prefix, i)]) for i in range(n)]
            codes = [self._dataset(group['%s_label%d' % (prefix, i)]) for i in range(n)]
            return pd.MultiIndex(levels=levels, codes=codes,
                                 names=[level.name for level in levels])

        kind = _text(attr(group, 'pandas_type'))
        if kind != 'frame':
            raise unsupported("is a pandas object of the type " + repr(kind))
        try:
            columns, rows = axis('axis0'), axis('axis1')
            blocks = []
            for i in range(int(attr(group, 'nblocks'))):
                node = group['block%d_values' % i]
                if not isinstance(node, self.h5py.Dataset) or node.dtype.kind not in 'iufc':
                    raise unsupported("has columns that are not numbers")
                values = self._dataset(node)
                items = index(group['block%d_items' % i])
                if values.shape != (len(rows), len(items)):
                    values = values.T
                blocks.append(pd.DataFrame(values, index=rows, columns=items))
        except (KeyError, TypeError) as e:
            raise unsupported("is not laid out as a pandas DataFrame (" +
                              str(e) + ")") from e
        if len(blocks) == 0:
            return pd.DataFrame(index=rows, columns=columns)
        if len(blocks) == 1 and len(columns) == blocks[0].shape[1]:
            frame = blocks[0]
            frame.columns = columns
            return frame
        if not columns.is_unique:
            raise unsupported("has columns of several data types under "
                              "repeated labels")
        return pd.concat(blocks, axis=1).reindex(columns=columns)
