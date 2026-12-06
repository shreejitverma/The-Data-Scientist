# Obsidian setup

The repo is an Obsidian vault. Settings are committed; plugin code is not.

```sh
python3 tools/obsidian/bootstrap.py          # install the 24 pinned plugins into .obsidian/plugins/
python3 tools/obsidian/bootstrap.py --check  # show plugins that are missing or out of date
```

- `plugins.lock.json` pins each community plugin to a release tag and the sha256 of each release asset; the bootstrap refuses any file whose hash differs.
- The lock matches The-Quant-Prep's, plus PDF++ for the archive's PDFs.
- To upgrade a plugin, change its `version`, `tag` and hashes together, hashing the GitHub release assets rather than an installed copy (Obsidian rewrites installed `main.js`).
- Committed settings: `app.json`, `core-plugins.json`, `community-plugins.json`, and `data.json` for obsidian-git (no automatic commit or push), homepage, templater and periodic-notes.
- Per-machine state (`workspace*.json`, caches, plugin bundles) is gitignored.
