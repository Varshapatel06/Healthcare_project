# How we work (team Ctrl+Win)

## Branches
| Member | Branch | Folder you edit |
| --- | --- | --- |
| M1 | `vision` | `vision/` |
| M2 | `audio` | `audio/`, `demo_clips/README.md` |
| M3 | `engine` | `engine/`, `tools/`, `run_all.py`, `tests/` |
| M4 | `dashboard` | `dashboard/` |

`main` = always working. Only M3 merges into `main` (via Pull Request).

## Rules
1. Work ONLY in your own folder.
2. `shared/contract.py` is frozen. A change needs all 4 to agree; then M3 commits it to main.
3. Never commit `.env`, API keys, `sentinel.db`, models or video/audio files.
4. Pull main into your branch often: `git pull origin main`.
5. Before a PR, run `python -m pytest -q tests` (must pass).

## Daily flow
```
git checkout <your-branch>
git pull origin main          # get everyone's latest
... work, test ...
git add <your-folder>
git commit -m "vision: add low_light check"
git push origin <your-branch>
# open a Pull Request into main on GitHub
```
