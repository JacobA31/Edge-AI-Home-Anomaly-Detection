CREATE TABLE system_logs (
    log_id BIGSERIAL PRIMARY KEY,
    device_id TEXT NOT NULL REFERENCES devices(device_id) ON DELETE CASCADE,
    code TEXT NOT NULL,
    level TEXT NOT NULL CHECK (level IN ('info','warning','error')),
    message TEXT NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    record_key TEXT UNIQUE
);
CREATE INDEX system_logs_device_time ON system_logs(device_id,recorded_at DESC,log_id DESC);

CREATE TABLE notification_attempts (
    attempt_id BIGSERIAL PRIMARY KEY,
    notification_id UUID NOT NULL REFERENCES email_notifications(notification_id) ON DELETE CASCADE,
    status TEXT NOT NULL CHECK (status IN ('sent','previewed','pending','failed','uncertain','cancelled')),
    reason TEXT,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX notification_attempts_job ON notification_attempts(notification_id,attempt_id DESC);
