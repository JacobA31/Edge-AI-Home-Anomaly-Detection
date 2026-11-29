ALTER TABLE devices
    ADD COLUMN connection_state TEXT NOT NULL DEFAULT 'unknown'
        CHECK (connection_state IN ('unknown','online','offline')),
    ADD COLUMN connection_changed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    ADD COLUMN tracking_started_at TIMESTAMPTZ NOT NULL DEFAULT now();

CREATE TABLE device_status_history (
    status_id BIGSERIAL PRIMARY KEY,
    device_id TEXT NOT NULL REFERENCES devices(device_id) ON DELETE CASCADE,
    status TEXT NOT NULL CHECK (status IN ('unknown','online','offline')),
    source TEXT NOT NULL CHECK (source IN ('baseline','message','heartbeat_timeout')),
    changed_at TIMESTAMPTZ NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX device_status_history_time ON device_status_history(device_id,changed_at,status_id);
INSERT INTO device_status_history(device_id,status,source,changed_at)
    SELECT device_id,'unknown','baseline',tracking_started_at FROM devices;

CREATE TABLE monitoring_history (
    history_id BIGSERIAL PRIMARY KEY,
    device_id TEXT NOT NULL REFERENCES devices(device_id) ON DELETE CASCADE,
    state TEXT NOT NULL CHECK (state IN ('active','muted','unknown')),
    source TEXT NOT NULL CHECK (source IN ('heartbeat','device_muted','device_unmuted','command','consent')),
    reported_at TIMESTAMPTZ NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    applied BOOLEAN NOT NULL,
    record_key TEXT NOT NULL UNIQUE
);
CREATE INDEX monitoring_history_time ON monitoring_history(device_id,recorded_at DESC,history_id DESC);
