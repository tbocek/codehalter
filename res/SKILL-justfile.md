# justfile
`just --list` shows the recipes, `just --show <recipe>` prints one.
- A recipe always runs, whatever is up to date. Each line is its own shell: a `cd` ends with its line.
- `{{var}}` is filled in by `just`, `$var` by the shell. Indent with spaces or tabs, not both.
- A new recipe gets a `#` comment above it, and names what it needs first as dependencies.
