# AI4Cities — Empire Bins

## Initial setup for data pipeline and backend

### macOS

Install Python 3.14 and Pipenv with [Homebrew](https://brew.sh/):

```bash
brew install python@3.14 pipenv
```

### Windows

Install [Python 3.14](https://www.python.org/downloads/windows/) and [Git](https://git-scm.com/downloads/win). Enable the Python installer's **Add Python to PATH** option if offered, then reopen PowerShell.

Install Pipenv:

```powershell
py -3.14 -m pip install pipenv
```

If `pipenv` is not recognized, use `py -3.14 -m pipenv` instead of `pipenv` in the commands below. See the [Pipenv installation guide](https://pipenv.pypa.io/en/stable/installation.html) for details.

### Both platforms

Clone the repository:

```bash
git clone https://github.com/hom-cv/ai4cities-empire-bins.git
cd ai4cities-empire-bins
```

Set up both Python environments:

```bash
cd backend
pipenv install --dev

cd ../data-pipeline
pipenv install --dev
```

`pipenv install` creates a virtual environment and installs the folder's dependencies. Add `--dev` to include development tools. Each folder has its own environment.

To add a package, run this in the folder that needs it:

```bash
pipenv install geopandas
```

This updates `Pipfile` and `Pipfile.lock`; commit both so teammates can install the same dependencies. GeoPandas is an example package.

Run Python inside the environment with:

```bash
pipenv run python --version
```
