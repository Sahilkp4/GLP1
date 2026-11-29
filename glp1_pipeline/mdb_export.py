"""Export the MedDRA tables from a MedDRA Desktop Browser data file to MedAscii files.

The Windows MedDRA Desktop Browser (MDB) stores a MedDRA release as one .NET DataSet saved
with BinaryFormatter ("MedDRA 29.1 - English.dat"). This script reads that file with a small
pure-Python parser for the MS-NRBF format. It only reads data and never executes code from the
file. It then writes the '$'-delimited MedAscii files (llt.asc, pt.asc, soc.asc, mdhier.asc, ...)
that simple_symptom_finder.py / meddra_utils.load_meddra read.

MedDRA is licensed data: keep the exported folder local and do not share or publish it.

Usage:
  python mdb_export.py "MDB568English291/MedDRA 29.1 - English.dat" meddra_29_1 [--list]
"""
import argparse
import io
import os
import struct
import sys

# --------------------------------------------------------------------------------------
# MS-NRBF reader (just enough for System.Data.DataSet in binary remoting format)
# --------------------------------------------------------------------------------------
PRIM = {1: "?", 2: "B", 6: "d", 7: "h", 8: "i", 9: "q", 10: "b", 11: "f", 12: "q", 13: "Q",
        14: "H", 15: "I", 16: "Q"}


class Ref:
    __slots__ = ("id",)

    def __init__(self, i):
        self.id = i


class Obj(dict):
    """A deserialized class instance: member name -> value; .cls holds the class name."""
    cls = ""


class NRBF:
    def __init__(self, data):
        self.f = io.BytesIO(data)
        self.objects = {}
        self.classes = {}  # object id -> (name, member names, binary types, additional info)
        self.root_id = None

    # --- primitives
    def _read(self, fmt):
        size = struct.calcsize("<" + fmt)
        return struct.unpack("<" + fmt, self.f.read(size))[0]

    def i32(self):
        return self._read("i")

    def byte(self):
        return self.f.read(1)[0]

    def lps(self):
        n, shift = 0, 0
        while True:
            b = self.byte()
            n |= (b & 0x7F) << shift
            if not b & 0x80:
                break
            shift += 7
        return self.f.read(n).decode("utf-8")

    def prim(self, t):
        if t in (5, 18):  # Decimal, String
            return self.lps()
        if t == 3:  # Char (UTF-8, 1-4 bytes)
            b = self.f.read(1)
            n = 1 if b[0] < 0x80 else 2 if b[0] < 0xE0 else 3 if b[0] < 0xF0 else 4
            return (b + self.f.read(n - 1)).decode("utf-8")
        if t == 17:
            return None
        return self._read(PRIM[t])

    # --- records
    def parse(self):
        while True:
            rt = self.byte()
            if rt == 11:  # MessageEnd
                break
            self.record(rt)
        return self.resolve(self.objects[self.root_id])

    def record(self, rt=None):
        """Read one record; returns its value (or ('nulls', n) for null runs)."""
        if rt is None:
            rt = self.byte()
        if rt == 0:  # SerializedStreamHeader
            self.root_id = self.i32()
            self.f.read(12)
            return None
        if rt == 12:  # BinaryLibrary
            self.i32(), self.lps()
            return self.record()  # a library record precedes the object it describes
        if rt in (2, 3, 4, 5):
            oid, name = self.i32(), self.lps()
            names = [self.lps() for _ in range(self.i32())]
            if rt in (4, 5):
                btypes = [self.byte() for _ in names]
                extra = [self.type_info(b) for b in btypes]
            else:
                btypes, extra = [None] * len(names), [None] * len(names)
            if rt in (3, 5):
                self.i32()  # library id
            self.classes[oid] = (name, names, btypes, extra)
            return self.members(oid, oid)
        if rt == 1:  # ClassWithId: reuse metadata of an earlier class
            oid, meta = self.i32(), self.i32()
            return self.members(oid, meta)
        if rt == 6:
            oid = self.i32()
            self.objects[oid] = self.lps()
            return self.objects[oid]
        if rt == 7:  # BinaryArray
            oid, kind, rank = self.i32(), self.byte(), self.i32()
            lengths = [self.i32() for _ in range(rank)]
            if kind in (3, 4, 5):
                [self.i32() for _ in range(rank)]
            btype = self.byte()
            info = self.type_info(btype)
            total = 1
            for n in lengths:
                total *= n
            vals = ([self.prim(info) for _ in range(total)] if btype == 0
                    else self.elements(total))
            self.objects[oid] = vals
            return vals
        if rt == 8:
            return self.prim(self.byte())
        if rt == 9:
            return Ref(self.i32())
        if rt == 10:
            return None
        if rt == 13:
            return ("nulls", self.byte())
        if rt == 14:
            return ("nulls", self.i32())
        if rt == 15:  # ArraySinglePrimitive
            oid, n, t = self.i32(), self.i32(), self.byte()
            if t == 2:
                vals = self.f.read(n)
            else:
                fmt = PRIM.get(t)
                vals = (list(struct.unpack(f"<{n}{fmt}", self.f.read(n * struct.calcsize(fmt))))
                        if fmt else [self.prim(t) for _ in range(n)])
            self.objects[oid] = vals
            return vals
        if rt in (16, 17):  # ArraySingleObject / ArraySingleString
            oid, n = self.i32(), self.i32()
            self.objects[oid] = self.elements(n)
            return self.objects[oid]
        raise ValueError(f"unsupported NRBF record type {rt} at offset {self.f.tell() - 1}")

    def type_info(self, btype):
        if btype in (0, 7):
            return self.byte()
        if btype == 3:
            return self.lps()
        if btype == 4:
            name = self.lps()
            self.i32()
            return name
        return None

    def elements(self, n):
        out = []
        while len(out) < n:
            v = self.record()
            if isinstance(v, tuple) and v and v[0] == "nulls":
                out.extend([None] * v[1])
            else:
                out.append(v)
        return out

    def members(self, oid, meta):
        name, names, btypes, extra = self.classes[meta]
        obj = Obj()
        obj.cls = name
        self.objects[oid] = obj
        for m, b, x in zip(names, btypes, extra):
            obj[m] = self.prim(x) if b == 0 else self.record()
        return obj

    def resolve(self, v, seen=None):
        seen = set() if seen is None else seen
        if isinstance(v, Ref):
            v = self.objects.get(v.id)
        if id(v) in seen:
            return v
        if isinstance(v, Obj):
            seen.add(id(v))
            for k in list(v):
                v[k] = self.resolve(v[k], seen)
        elif isinstance(v, list):
            seen.add(id(v))
            for i, x in enumerate(v):
                v[i] = self.resolve(x, seen)
        return v


# --------------------------------------------------------------------------------------
# DataSet -> tables
# --------------------------------------------------------------------------------------
def _unwrap(v):
    """System.Collections.ArrayList -> its first _size items; arrays pass through."""
    if isinstance(v, Obj) and "_items" in v:
        return list(v["_items"])[: v.get("_size", len(v["_items"]))]
    return v


def read_dataset(path):
    """Return {table_name: (column_names, rows)} from an MDB .dat file."""
    with open(path, "rb") as fh:
        ds = NRBF(fh.read()).parse()
    n_tables = ds["DataSet.Tables.Count"]
    tables = {}
    for t in range(n_tables):
        schema = NRBF(bytes(ds[f"DataSet.Tables_{t}"])).parse()  # nested DataTable schema
        name = schema["DataTable.TableName"]
        ncols = schema["DataTable.Columns.Count"]
        cols = [schema[f"DataTable.DataColumn_{c}.ColumnName"] for c in range(ncols)]
        n = ds[f"DataTable_{t}.Records.Count"]
        records = _unwrap(ds[f"DataTable_{t}.Records"])  # one array of values per column
        records = [_unwrap(c) for c in records]
        rows =[[records[c][r] for c in range(ncols)] for r in range(n)]
        tables[name] = (cols, rows)
    return tables


# Column order of the official MedAscii files (MedDRA "Distribution File Format" document).
MEDASCII = {
    "llt.asc": ["llt_code", "llt_name", "pt_code", "llt_whoart_code", "llt_harts_code",
                "llt_costart_sym", "llt_icd9_code", "llt_icd9cm_code", "llt_icd10_code",
                "llt_currency", "llt_jart_code"],
    "pt.asc": ["pt_code", "pt_name", "null_field", "pt_soc_code", "pt_whoart_code",
               "pt_harts_code", "pt_costart_sym", "pt_icd9_code", "pt_icd9cm_code",
               "pt_icd10_code", "pt_jart_code"],
    "soc.asc": ["soc_code", "soc_name", "soc_abbrev", "soc_whoart_code", "soc_harts_code",
                "soc_costart_sym", "soc_icd9_code", "soc_icd9cm_code", "soc_icd10_code",
                "soc_jart_code"],
    "mdhier.asc": ["pt_code", "hlt_code", "hlgt_code", "soc_code", "pt_name", "hlt_name",
                   "hlgt_name", "soc_name", "soc_abbrev", "null_field", "pt_soc_code",
                   "primary_soc_fg"],
}


def _norm(s):
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def match_table(tables, fname):
    """Find the DataSet table whose columns cover the MedAscii file's key columns."""
    want = MEDASCII[fname]
    best, best_score = None, 0
    for name, (cols, _) in tables.items():
        have = {_norm(c) for c in cols}
        score = sum(_norm(w) in have for w in want)
        if score > best_score:
            best, best_score = name, score
    return best if best_score >= min(4, len(want)) else None


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "Y" if v else "N"
    return str(v)


def export(tables, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    written = {}
    for fname, want in MEDASCII.items():
        by_name = {n.upper(): n for n in tables}.get(fname.split(".")[0].upper())
        tname = by_name or match_table(tables, fname)
        if not tname:
            print(f"[warn] no table found for {fname}", file=sys.stderr)
            continue
        cols, rows = tables[tname]
        idx = {_norm(c): i for i, c in enumerate(cols)}
        with open(os.path.join(out_dir, fname), "w", encoding="utf-8") as fh:
            for r in rows:
                vals = [_fmt(r[idx[_norm(w)]]) if _norm(w) in idx else "" for w in want]
                fh.write("$".join(vals) + "$\n")
        written[fname] = (tname, len(rows))
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dat")
    ap.add_argument("out_dir", nargs="?", default="meddra_29_1")
    ap.add_argument("--list", action="store_true", help="only list tables and columns")
    args = ap.parse_args()
    tables = read_dataset(args.dat)
    for name, (cols, rows) in tables.items():
        print(f"{name}: {len(rows):,} rows  {cols}")
    if args.list:
        return
    for fname, (tname, n) in export(tables, args.out_dir).items():
        print(f"wrote {args.out_dir}/{fname} from table {tname!r} ({n:,} rows)")


if __name__ == "__main__":
    main()
