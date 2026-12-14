# FabSim

Mini smart-factory simulation combining a SECS/GEM equipment simulator, async event ingestion pipeline, SPC/FDC auto-hold engine, and a WM-811K wafer-map defect classifier (CNN).

## Stack

- **Backend & Services:** Python 3.12, FastAPI, `secsgem`, Redis, TimescaleDB/PostgreSQL (`asyncpg`)
- **ML:** PyTorch (optional `ml` extra) for WM-811K wafer-map classification
- **Observability:** Grafana dashboards provisioned out of the box
- **Orchestration:** Docker Compose & `Makefile`

## Quick Start

```bash
# Start all services
make up

# Run clean start + acceptance demo
make demo

# Run tests & linter
make test
make lint
```

To train the wafer-map CNN locally, place `LSWMD.pkl` in the repository root and run:

```bash
make train
```
