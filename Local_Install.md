# Local Install

You can use the hosted web app at https://scen-opt.woodingben.com without installing anything. Run Scen-Opt on your own machine when:

- your problems take a long time to solve;
- your data must not leave your computer;
- you need solvers that are not installed on the server;
- you want to use the Python API.

There are two ways to run it locally:

- [Option 1: Python](#option-1-python), from a clone of the repository;
- [Option 2: Docker](#option-2-docker), which needs no Python setup.

## Option 1: Python

### Requirements

- **Python 3.12.** The Docker image (`python:3.12-slim`) and the CI test workflow both use 3.12, and the README asks for Python 3.12 or newer.
- `git` and `pip`.
- On minimal Linux systems, a compiler toolchain may be needed if a package has no prebuilt wheel for your platform. The Dockerfile installs `gcc`, `g++`, `gfortran`, `libopenblas-dev`, `git` and `cmake` for this purpose.

Scen-Opt is not a pip-installable package. You clone the repository and run it from the cloned folder.

### Install

macOS / Linux:

```bash
git clone https://github.com/Kiguli/Scen-Opt.git
cd Scen-Opt
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
git clone https://github.com/Kiguli/Scen-Opt.git
cd Scen-Opt
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` pins the exact versions it installs, including:

| Purpose | Packages |
|---|---|
| Optimization modelling | CVXPY 1.7.2 |
| Web server | Flask 3.1.3 |
| Risk-bound computation | JAX / jaxlib 0.6.2 |
| Numerics | NumPy 2.2.6, SciPy 1.15.3 |
| File formats | pandas, openpyxl (Excel), pyarrow (Parquet) |
| Solvers | CLARABEL, OSQP, SCS, and the MOSEK Python package (`Mosek==11.0.28`) |

The MOSEK package is installed by default, but MOSEK only works with a licence. See [MOSEK licence](#mosek-licence) below.

### Optional solvers

```bash
pip install -r requirements-solvers.txt
```

This installs further open-source solver packages (unpinned): `cvxopt`, `ecos`, `piqp`, `proxsuite`, `highspy` and `daqp`. The Docker image includes them. You can also install any other solver that CVXPY supports, following the [CVXPY solver documentation](https://www.cvxpy.org/tutorial/solvers/index.html).

To see which solvers CVXPY finds:

```bash
python -c "import cvxpy as cp; print(cp.installed_solvers())"
```

With only `requirements.txt` installed, this prints `['CLARABEL', 'MOSEK', 'OSQP', 'SCIPY', 'SCS']`. The web interface lists the same solvers, filtered by the active tab. For example, OSQP and SCIPY are shown for QPs only, so the LP tab offers CLARABEL, MOSEK and SCS. CLARABEL is the first entry and is selected by default.

### MOSEK licence

MOSEK is the recommended solver: it is the most stable for these problems, and all published results were computed with it. It is a commercial solver. Academic licences are free; see [mosek.com/products/academic-licenses](https://www.mosek.com/products/academic-licenses/). There are three ways to give Scen-Opt a licence:

- **In the web interface.** When **MOSEK** is selected and you press **Solve**, a *MOSEK License Required* dialog opens. It has two options:
  - **Upload & Solve.** Choose your `mosek.lic` file. The server writes it to a temporary directory and runs the solve in a separate Python process that reads the licence from there. The directory is deleted afterwards. The browser keeps the licence in session storage, so later solves in the same session skip the dialog. While a licence is cached, a "mosek.lic cached" badge with a **× Clear** button appears under the solver menu.
  - **I have a local license.** Nothing is uploaded. MOSEK looks for a licence in its usual places: the default location `~/mosek/mosek.lic`, or the file named by the `MOSEKLM_LICENSE_FILE` environment variable of the process that started the server.
- **From Python.** MOSEK uses the same default location or `MOSEKLM_LICENSE_FILE`.
- **With Docker.** See [Docker and MOSEK](#mosek-licence-in-docker) below.

If MOSEK cannot find a valid licence, the solve does not stop with a crash. Instead, the **Error** row of the results table shows `MOSEK license cannot be located or is incorrect.`

### Start the web app

```bash
python app.py
```

Then open **http://127.0.0.1:5000** in a browser.

- This command starts Flask's development server in debug mode. The server listens only on `127.0.0.1`.
- Stop it with `Ctrl+C`.

To use a different port, run:

```bash
flask --app app run --port 5001
```

Then open http://127.0.0.1:5001. With this command, debug mode is off.

> **macOS note.** The AirPlay Receiver service also listens on port 5000. On a test machine, `http://localhost:5000` reached AirPlay (HTTP 403 Forbidden) and `http://127.0.0.1:5000` reached Scen-Opt. If you see a 403 page, do one of the following:
> - use `127.0.0.1` instead of `localhost`;
> - start Scen-Opt on another port;
> - turn off AirPlay Receiver in System Settings.

The development server is meant for one user on one machine. To serve Scen-Opt to other people, use a production WSGI server. The Docker image uses Gunicorn with the following command (install it first with `pip install gunicorn`):

```bash
gunicorn --bind 0.0.0.0:5000 --workers 2 --timeout 7200 app:app
```

The long timeout of 7200 s (two hours) is there because a single solve can take a long time.

### Run the tests

From the repository root:

```bash
pip install pytest
python -m pytest tests/ -v
```

`pyproject.toml` sets the test path and puts the repository root on the Python path. At the time of writing, the suite has 52 tests and takes a few minutes, because many tests call the solvers. GitHub Actions runs the tests on Python 3.12 for every push and pull request.

### Run the benchmark scripts

Each folder under [`benchmarks/`](https://github.com/Kiguli/Scen-Opt/tree/master/benchmarks) has a `run.py` that solves the problem and prints the results. For example:

```bash
cd benchmarks/LP_half_width_2d
python run.py      # solve and print the results
python plot.py     # draw the figure (needs matplotlib)
```

- **`run.py` uses MOSEK.** Every `run.py` calls the solver with `solver='MOSEK'`. Without a MOSEK licence, change that argument to another installed solver, e.g. `'CLARABEL'`. With that change, `LP_half_width_2d/run.py` reproduces the published numbers: half-width 0.498310, $k = 2$, risk bounds [0.0000, 0.2085].
- **`run.py` overwrites the committed results.** It writes `results/metrics.json` and `results/solution.csv`.
- **Some scripts need extra packages** that `requirements.txt` does not include:
  - every `plot.py` needs `matplotlib`;
  - the `generate.py` scripts of the Wine and Breast Cancer benchmarks need `scikit-learn`;
  - the Portfolio benchmark's `generate.py` needs `yfinance`.

You do not need to run the scripts to use a benchmark in the web interface. Each `data/` folder has ready-to-upload program files; see [First Example: Web Interface](Web_Example).

## Option 2: Docker

You need [Docker](https://docs.docker.com/get-docker/) installed.

### Run the published image

```bash
docker run -p 5000:5000 ghcr.io/kiguli/scen-opt:latest
```

Then open http://localhost:5000 (on macOS, http://127.0.0.1:5000; see the note above).

**Image tags:**

| Tag | Contents |
|---|---|
| `latest` | The current `master` branch |
| `v1.0`, and so on | One tag per release. Use a release tag for an exact, reproducible version, e.g. `docker run -p 5000:5000 ghcr.io/kiguli/scen-opt:v1.0` (available once v1.0 is released). |

**Platform.** The published image is built for `linux/amd64` only. On ARM machines, such as Apple-silicon Macs, add `--platform linux/amd64` so that Docker runs it under emulation:

```bash
docker run --platform linux/amd64 -p 5000:5000 ghcr.io/kiguli/scen-opt:latest
```

**What the image contains:**

- the web app: `app.py`, `src/`, `templates/` and `static/`;
- the packages from `requirements.txt` and `requirements-solvers.txt`, plus Gunicorn.

It does **not** contain the `benchmarks/` or `tests/` folders. Download benchmark files from the [repository](https://github.com/Kiguli/Scen-Opt/tree/master/benchmarks) to upload them.

### Change the port

```bash
docker run -p 8080:5000 ghcr.io/kiguli/scen-opt:latest
```

Then open http://localhost:8080.

### MOSEK licence in Docker

Mount your licence file at the default MOSEK location inside the container:

```bash
docker run -p 5000:5000 \
  -v /path/to/mosek.lic:/home/appuser/mosek/mosek.lic:ro \
  ghcr.io/kiguli/scen-opt:latest
```

When the licence dialog appears, choose **I have a local license**. Alternatively, upload the licence through the dialog as described [above](#mosek-licence).

### More Gunicorn workers

The image starts Gunicorn with 2 workers. To use more, give the full start command after the image name:

```bash
docker run -p 5000:5000 ghcr.io/kiguli/scen-opt:latest \
  gunicorn --bind 0.0.0.0:5000 --workers 4 --timeout 7200 app:app
```

### Build the image yourself

```bash
git clone https://github.com/Kiguli/Scen-Opt.git
cd Scen-Opt
docker build -t scen-opt .
docker run -p 5000:5000 scen-opt
```

After pulling new changes, run `docker build -t scen-opt .` again.

## Next steps

- [First Example: Web Interface](Web_Example): solve a first problem in the browser.
- [First Example: Python Calls](API_Example): solve the same kind of problem from a Python script.
