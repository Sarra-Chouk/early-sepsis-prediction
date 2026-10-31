# Local data only

This infrastructure does not download or inspect PhysioNet patient data.
`raw/` is reserved for locally managed source files. Its tracked empty-file
placeholder was replaced by local directory contents during this session outside
this implementation; those contents were left untouched.
Future `interim/`, `processed/` and `splits/` contents are ignored by Git.
Do not commit patient records or identifier manifests. Tests generate synthetic
data in memory and temporary directories only.
