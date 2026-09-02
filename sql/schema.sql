CREATE EXTENSION IF NOT EXISTS timescaledb;

CREATE TABLE tools (
    tool_id    text PRIMARY KEY,
    type       text NOT NULL,
    chambers   text[] NOT NULL,
    status     text NOT NULL DEFAULT 'OFFLINE' CHECK (status IN ('IDLE','PROCESSING','PAUSED','OFFLINE')),
    host       text NOT NULL,
    port       int  NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE lots (
    lot_id       text PRIMARY KEY,
    product      text NOT NULL,
    route        text[] NOT NULL,
    current_step int  NOT NULL DEFAULT 0,          -- index into route of the step being / to be run
    state        text NOT NULL DEFAULT 'WAITING'
                 CHECK (state IN ('WAITING','PROCESSING','ON_HOLD','COMPLETE','SCRAPPED')),
    tool_id      text REFERENCES tools,             -- set while a step is running on a tool
    created_at   timestamptz NOT NULL DEFAULT now(),
    updated_at   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE wafers (
    wafer_id text PRIMARY KEY,
    lot_id   text NOT NULL REFERENCES lots,
    slot     int  NOT NULL CHECK (slot BETWEEN 1 AND 25)
);

CREATE TABLE wafer_steps (                         -- genealogy (FR-3.5)
    wafer_id text NOT NULL REFERENCES wafers,
    step     text NOT NULL,
    tool_id  text NOT NULL,
    chamber  text,
    recipe   text,
    start_ts timestamptz,
    end_ts   timestamptz,
    PRIMARY KEY (wafer_id, step, tool_id)
);

CREATE TABLE events (                              -- raw S6F11 / S5F1 / host events, idempotent
    event_id text PRIMARY KEY,
    tool_id  text NOT NULL,
    lot_id   text,
    wafer_id text,
    ceid     text NOT NULL,
    name     text NOT NULL,
    ts       timestamptz NOT NULL,
    payload  jsonb NOT NULL
);
CREATE INDEX ON events (name, ts);

CREATE TABLE trace (
    ts       timestamptz NOT NULL,
    tool_id  text NOT NULL,
    wafer_id text NOT NULL,
    step     text NOT NULL,
    param    text NOT NULL,
    value    double precision NOT NULL,
    UNIQUE (tool_id, wafer_id, step, param, ts)
);
SELECT create_hypertable('trace', 'ts', chunk_time_interval => interval '1 hour');
ALTER TABLE trace SET (timescaledb.compress, timescaledb.compress_segmentby = 'tool_id, param');
SELECT add_compression_policy('trace', interval '1 day');

CREATE TABLE wafer_step_summary (
    wafer_id text NOT NULL,
    step     text NOT NULL,
    tool_id  text NOT NULL,
    param    text NOT NULL,
    mean     double precision, std double precision, max double precision, slope double precision,
    ts       timestamptz NOT NULL,
    PRIMARY KEY (wafer_id, step, tool_id, param)
);

CREATE TABLE control_limits (
    chart_id    text NOT NULL,                     -- tool:step:param:mean
    tool_id     text NOT NULL,
    step        text NOT NULL,
    param       text NOT NULL,
    center      double precision NOT NULL,
    sigma       double precision NOT NULL,
    ucl         double precision NOT NULL,
    lcl         double precision NOT NULL,
    version     int NOT NULL,
    n_baseline  int NOT NULL,
    computed_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (chart_id, version)
);

CREATE TABLE violations (
    violation_id bigserial PRIMARY KEY,
    chart_id     text NOT NULL,
    tool_id      text NOT NULL,
    lot_id       text,
    wafer_id     text NOT NULL,
    rule         text NOT NULL CHECK (rule IN ('WE1','WE2','WE3','WE4','EWMA','T2')),
    value        double precision NOT NULL,
    severity     text NOT NULL,
    action       text NOT NULL,
    ts           timestamptz NOT NULL DEFAULT now(),
    UNIQUE (chart_id, wafer_id, rule)
);

CREATE TABLE wafer_maps (
    wafer_id     text NOT NULL,
    step         text NOT NULL,
    tool_id      text NOT NULL,
    source_index int  NOT NULL,                    -- row index into WM-811K (LSWMD.pkl)
    map_path     text NOT NULL,
    PRIMARY KEY (wafer_id, step)
);

CREATE TABLE predictions (
    wafer_id      text NOT NULL,
    step          text NOT NULL,
    model_version text NOT NULL,
    label         text NOT NULL,
    confidence    double precision NOT NULL,
    ts            timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (wafer_id, step, model_version)
);

CREATE TABLE holds (
    hold_id      bigserial PRIMARY KEY,
    lot_id       text NOT NULL REFERENCES lots,
    source       text NOT NULL CHECK (source IN ('SPC','FDC','WAFERMAP','MANUAL')),
    reason_code  text NOT NULL,
    evidence_ref text,
    tool_id      text,
    state        text NOT NULL DEFAULT 'OPEN' CHECK (state IN ('OPEN','CLOSED')),
    created_at   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE hold_actions (                        -- audit trail
    id          bigserial PRIMARY KEY,
    hold_id     bigint NOT NULL REFERENCES holds,
    action      text NOT NULL,                     -- CREATE | CLOSE
    disposition text,
    "user"      text NOT NULL,
    comment     text NOT NULL,
    ts          timestamptz NOT NULL DEFAULT now()
);

INSERT INTO tools (tool_id, type, chambers, host, port) VALUES
    ('CVD-01',  'CVD',  '{A,B}', 'equipment', 5001),
    ('ETCH-01', 'ETCH', '{A,B}', 'equipment', 5002),
    ('ETCH-02', 'ETCH', '{A,B}', 'equipment', 5003),
    ('CMP-01',  'CMP',  '{A,B}', 'equipment', 5004);
