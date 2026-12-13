# Abandoned runs

Ledger files that must not be aggregated into published numbers. `bench/report.py` globs
`results/raw/*.jsonl`, so anything in this subdirectory is out of every table it renders.

## 20261212T152404Z.jsonl - the geom A/B that measured its own thermometer

Four passes, `-r 3`, tg128: `geom` 28.51 t/s at 23 C, `baseline` 28.41, `baseline` 25.83, `geom`
**15.99 t/s at 39 C**. Reported as a -19% regression; it is thermal drift between passes on a card that
cannot lock its clock (docs/CALIBRATION.md). Kept because it is the evidence that the cooling rule was
needed - and because deleting an inconvenient run is exactly what a ledger exists to prevent.
