"""Profileur tabulaire à mémoire bornée (CSV / TSV / XLSX / Parquet) pour agents locaux.

Chemin:
    CLI / Agent tool ``profile_table`` -> profile_table(path) -> _profile_rows()
        -> TurnContext.add_exact_value() (sommes, moyennes, effectifs vérifiés) & EvidenceLedger

Contrats:
    - Parcours en une passe à RAM bornée (aucune dépendance obligatoire à pandas).
    - Repli XLSX stdlib multi-feuilles via ``_iter_xlsx_all_sheets_stdlib`` si ``openpyxl`` est absent.
    - Retourne un résumé JSON compact et exact (lignes, nuls, stats numériques, top corrélations).

Math:
    - Algorithme en ligne de Welford: delta = x - mean ; mean += delta / n ; M2 += delta * (x - mean).
    - Bascule au-delà de ``max_distinct_track`` vers ``HyperLogLog(p=12)`` (cardinalité) et ``MisraGries(k=32)`` (fréquences).
    - Nombre de colonnes corrélées borné par la RAM libre: k(k-1)/2 <= pair_budget -> k = floor((1 + sqrt(1 + 8*pair_budget)) / 2).
"""

from __future__ import annotations

import csv
import math
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from core.alloc import HyperLogLog, MisraGries


def _try_float(val: str) -> float | None:
    s = (val or "").strip().replace(" ", "")
    if not s:
        return None
    try:
        x = float(s)
        return x if math.isfinite(x) else None
    except ValueError:
        return None


def _adaptive_corr_cols(n_cols: int, max_corr_cols: int | None = None) -> int:
    """Choose number of columns tracked for pairwise Pearson correlation from available RAM."""
    if n_cols <= 1:
        return n_cols
    if max_corr_cols is not None:
        return max(0, min(n_cols, int(max_corr_cols)))
    try:
        from core.runtime import probe_ram

        _, free_b = probe_ram()
        # Reserve at most ~1/64 of free RAM for pairwise accumulators (~200 bytes/pair in Python dicts).
        pair_budget = max(66, min(65536, int(free_b) // (64 * 200)))
    except Exception:
        pair_budget = 4096
    # k*(k-1)/2 <= pair_budget  =>  k <= (1 + sqrt(1 + 8*pair_budget)) / 2
    k = int((1.0 + math.sqrt(1.0 + 8.0 * pair_budget)) / 2.0)
    return min(n_cols, max(2, k))


def _profile_rows(
    columns: list[str],
    row_iter,
    *,
    max_distinct_track: int = 2000,
    max_corr_cols: int | None = None,
) -> dict:
    n_cols = len(columns)
    n_rows = 0
    nulls = [0] * n_cols
    num_count = [0] * n_cols
    sums = [0.0] * n_cols
    mean = [0.0] * n_cols
    m2 = [0.0] * n_cols
    mins = [math.inf] * n_cols
    maxs = [-math.inf] * n_cols
    counters: list[Counter | None] = [Counter() for _ in range(n_cols)]
    hll_trackers: list[HyperLogLog | None] = [None] * n_cols
    mg_trackers: list[MisraGries | None] = [None] * n_cols
    # Adaptive pairwise covariance accumulator sized to available RAM (no fixed 12-col ceiling).
    cov_n: dict[tuple[int, int], int] = {}
    cov_sx: dict[tuple[int, int], float] = {}
    cov_sy: dict[tuple[int, int], float] = {}
    cov_sxx: dict[tuple[int, int], float] = {}
    cov_syy: dict[tuple[int, int], float] = {}
    cov_sxy: dict[tuple[int, int], float] = {}
    corr_cols = _adaptive_corr_cols(n_cols, max_corr_cols=max_corr_cols)

    for row in row_iter:
        n_rows += 1
        vals_num: list[float | None] = [None] * corr_cols
        for i in range(n_cols):
            raw = str(row[i]) if i < len(row) and row[i] is not None else ""
            sval = raw.strip()
            if sval == "":
                nulls[i] += 1
                continue
            ctr = counters[i]
            if ctr is not None:
                if sval in ctr or len(ctr) < max_distinct_track:
                    ctr[sval] += 1
                else:
                    # Transition seamlessly to streaming HyperLogLog + Misra-Gries heavy hitters.
                    hll = HyperLogLog(p=12)
                    mg = MisraGries(k=32)
                    for k_prev, c_prev in ctr.items():
                        hll.add(k_prev)
                        mg.add(k_prev, c_prev)
                    hll.add(sval)
                    mg.add(sval)
                    hll_trackers[i] = hll
                    mg_trackers[i] = mg
                    counters[i] = None
            else:
                hll_trackers[i].add(sval)  # type: ignore[union-attr]
                mg_trackers[i].add(sval)  # type: ignore[union-attr]
            x = _try_float(sval)
            if x is not None:
                num_count[i] += 1
                sums[i] += x
                delta = x - mean[i]
                mean[i] += delta / num_count[i]
                m2[i] += delta * (x - mean[i])
                if x < mins[i]:
                    mins[i] = x
                if x > maxs[i]:
                    maxs[i] = x
                if i < corr_cols:
                    vals_num[i] = x
        # Update online correlation sums for co-occurring numeric pairs
        for i in range(corr_cols):
            xi = vals_num[i]
            if xi is None:
                continue
            for j in range(i + 1, corr_cols):
                xj = vals_num[j]
                if xj is None:
                    continue
                k = (i, j)
                cov_n[k] = cov_n.get(k, 0) + 1
                cov_sx[k] = cov_sx.get(k, 0.0) + xi
                cov_sy[k] = cov_sy.get(k, 0.0) + xj
                cov_sxx[k] = cov_sxx.get(k, 0.0) + xi * xi
                cov_syy[k] = cov_syy.get(k, 0.0) + xj * xj
                cov_sxy[k] = cov_sxy.get(k, 0.0) + xi * xj

    col_summaries = []
    for i, name in enumerate(columns):
        non_null = n_rows - nulls[i]
        is_num = non_null > 0 and num_count[i] >= max(1, int(0.8 * non_null))
        if is_num:
            var = (m2[i] / (num_count[i] - 1)) if num_count[i] > 1 else 0.0
            col_summaries.append({
                "name": name,
                "type": "numeric",
                "nulls": nulls[i],
                "sum": round(sums[i], 6),
                "min": round(mins[i], 6),
                "max": round(maxs[i], 6),
                "mean": round(mean[i], 6),
                "std": round(math.sqrt(max(0.0, var)), 6),
            })
        else:
            ctr = counters[i]
            if ctr is not None:
                top = [[k, v] for k, v in ctr.most_common(3)]
                distinct_val: int = len(ctr)
                approx_flag = False
            else:
                top = [[k, v] for k, v in mg_trackers[i].most_common(3)]  # type: ignore[union-attr]
                distinct_val = int(hll_trackers[i].count())  # type: ignore[union-attr]
                approx_flag = True
            entry = {
                "name": name,
                "type": "text",
                "nulls": nulls[i],
                "distinct": distinct_val,
                "top": top,
            }
            if approx_flag:
                entry["distinct_approx"] = True
            col_summaries.append(entry)

    corrs = []
    for (i, j), cnt in cov_n.items():
        if cnt < 3:
            continue
        sx, sy = cov_sx[(i, j)], cov_sy[(i, j)]
        num = cnt * cov_sxy[(i, j)] - sx * sy
        dx = cnt * cov_sxx[(i, j)] - sx * sx
        dy = cnt * cov_syy[(i, j)] - sy * sy
        denom = math.sqrt(max(0.0, dx) * max(0.0, dy))
        if denom > 1e-12:
            r = max(-1.0, min(1.0, num / denom))
            corrs.append({"pair": [columns[i], columns[j]], "pearson_r": round(r, 4), "n": cnt})
    corrs.sort(key=lambda c: -abs(c["pearson_r"]))

    return {
        "rows": n_rows,
        "columns": col_summaries,
        "top_correlations": corrs[:6],
        "correlation_cols_tracked": corr_cols,
    }


def _iter_xlsx_all_sheets_stdlib(path: Path) -> list[tuple[str, list[str], list[list[str]]]]:
    """Zero-dependency XLSX multi-sheet reader via zipfile + XML."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path, "r") as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root_s = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root_s.findall("m:si", ns):
                shared.append("".join(t.text or "" for t in si.findall(".//m:t", ns)))
        sheet_names = sorted(n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
        if not sheet_names:
            raise ValueError(f"No worksheets found in {path}")
        results: list[tuple[str, list[str], list[list[str]]]] = []
        for s_path in sheet_names:
            s_label = Path(s_path).stem
            root_sh = ET.fromstring(zf.read(s_path))
            rows: list[list[str]] = []
            for row_el in root_sh.findall(".//m:sheetData/m:row", ns):
                vals: list[str] = []
                for c_el in row_el.findall("m:c", ns):
                    t = c_el.attrib.get("t", "")
                    v_el = c_el.find("m:v", ns)
                    if v_el is None or v_el.text is None:
                        vals.append("")
                    elif t == "s":
                        idx = int(v_el.text)
                        vals.append(shared[idx] if 0 <= idx < len(shared) else "")
                    else:
                        vals.append(v_el.text)
                rows.append(vals)
            if rows:
                results.append((s_label, rows[0], rows[1:]))
            else:
                results.append((s_label, [], []))
    return results


def profile_table(path: str | Path, *, max_rows: int | None = None) -> dict:
    """Profile a CSV, TSV, XLSX, or Parquet file in bounded memory and return exact compact stats."""
    fp = Path(path)
    if not fp.is_file():
        raise FileNotFoundError(f"Table file not found: {path}")
    ext = fp.suffix.lower()

    if ext in (".csv", ".tsv"):
        delim = "\t" if ext == ".tsv" else ","
        with fp.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            sample = fh.read(4096)
            fh.seek(0)
            if ext == ".csv" and ";" in sample and sample.count(";") > sample.count(","):
                delim = ";"
            reader = csv.reader(fh, delimiter=delim)
            header = next(reader, [])
            if not header:
                return {"path": str(fp), "rows": 0, "columns": [], "top_correlations": []}

            def _gen():
                for idx, row in enumerate(reader):
                    if max_rows is not None and idx >= int(max_rows):
                        break
                    yield row

            out = _profile_rows(header, _gen())
        return {"path": str(fp), "format": ext.lstrip("."), **out}

    if ext == ".xlsx":
        try:
            import openpyxl

            wb = openpyxl.load_workbook(fp, read_only=True, data_only=True)
            ws = wb.active
            it = ws.iter_rows(values_only=True)
            header = [str(c) if c is not None else f"col_{i}" for i, c in enumerate(next(it, ()))]
            def _gen_xl():
                for idx, row in enumerate(it):
                    if max_rows is not None and idx >= int(max_rows):
                        break
                    yield row
            out = _profile_rows(header, _gen_xl())
            wb.close()
            return {"path": str(fp), "format": "xlsx", **out}
        except ImportError:
            all_sheets = _iter_xlsx_all_sheets_stdlib(fp)
            if not all_sheets:
                return {"path": str(fp), "format": "xlsx_stdlib", "rows": 0, "columns": [], "top_correlations": []}
            profiles = {}
            for s_name, s_hdr, s_rows in all_sheets:
                rows_slice = s_rows[: int(max_rows)] if max_rows is not None else s_rows
                profiles[s_name] = _profile_rows(s_hdr, iter(rows_slice))
            first_name = all_sheets[0][0]
            res = {"path": str(fp), "format": "xlsx_stdlib", **profiles[first_name]}
            if len(all_sheets) > 1:
                res["sheets"] = profiles
            return res

    if ext == ".parquet":
        try:
            import polars as pl

            df = pl.scan_parquet(str(fp))
            if max_rows is not None:
                df = df.head(int(max_rows))
            mat = df.collect()
            return {"path": str(fp), "format": "parquet_polars", **_profile_rows(list(mat.columns), mat.iter_rows())}
        except ImportError:
            import duckdb

            lim = f" LIMIT {int(max_rows)}" if max_rows is not None else ""
            con = duckdb.connect(":memory:")
            rel = con.execute(f"SELECT * FROM read_parquet(?){lim}", [str(fp)])
            cols = [d[0] for d in rel.description]
            return {"path": str(fp), "format": "parquet_duckdb", **_profile_rows(cols, iter(rel.fetchall()))}

    raise ValueError(f"Unsupported table format '{ext}' (expected .csv, .tsv, .xlsx, .parquet)")
