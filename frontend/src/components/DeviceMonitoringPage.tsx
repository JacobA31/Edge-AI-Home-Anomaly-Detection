import { useEffect, useState } from "react";

import { ApiError } from "../api/client";
import { fetchDevices } from "../api/devices";
import type { Device } from "../api/devices";
import { fetchHistory, fetchMonitoring } from "../api/monitoring";
import type { HistoryItem, HistoryKind, MonitoringSummary } from "../api/monitoring";
import ConsentStatus from "./ConsentStatus";
import DeviceControls from "./DeviceControls";
import DeviceStatus from "./DeviceStatus";

const labels: Record<HistoryKind,string> = {
  connectivity: "Connectivity",monitoring: "Mute & resume",commands: "Remote requests",
  notifications: "Email status",logs: "System logs",
};

export function HistoryEntry({ item,kind }: { item: HistoryItem; kind: HistoryKind }) {
  const time = item.changed_at ?? item.reported_at ?? item.requested_at ?? item.recorded_at;
  const title = kind === "logs" ? item.message : kind === "commands" ? `${item.action} request`
    : kind === "notifications" ? "Alert email" : item.state ?? item.status;
  return <li className="timeline-entry">
    <div className="history-alert-heading"><strong>{title}</strong>
      {time && <time dateTime={time}>{new Date(time).toLocaleString()}</time>}
    </div>
    {(kind === "commands" || kind === "notifications") && <p className="status-badge">{item.status}</p>}
    {item.source && <p className="history-caption">{item.source === "heartbeat_timeout"
      ? "Inferred from missing check-ins; device shutdown is not confirmed."
      : item.source === "message" ? "Confirmed communication received by the server."
        : item.source === "baseline" ? "Start of observation; earlier connectivity is unknown."
          : `Device report via ${item.source.replaceAll("_"," ")}.`}</p>}
    {item.applied === false && <p className="history-caption">Historical report; it did not replace the current device state.</p>}
    {kind === "commands" && <p className="history-caption">{item.finished_at
      ? `Finished: ${new Date(item.finished_at).toLocaleString()}`
      : item.delivered_at ? "Collected by device; result not yet confirmed." : "No device execution confirmed."}</p>}
    {kind === "notifications" && <>
      <p className="history-caption">{item.delivery_mode === "preview" ? "Local preview" : item.delivery_mode === "smtp"
        ? "Email service submission" : "Email disabled"} · {item.attempt_count} attempts</p>
      {item.status === "sent" && <p className="history-caption">Accepted by the email service; inbox delivery is not confirmed.</p>}
      {item.last_error && <p className="error">{item.last_error}</p>}
      {item.attempts && item.attempts.length > 0 && <details><summary>Recent submission attempts</summary>
        <ul>{item.attempts.map((attempt) => <li key={attempt.attempt_id}>
          {new Date(attempt.recorded_at).toLocaleString()} · {attempt.status}
          {attempt.reason && ` · ${attempt.reason}`}
        </li>)}</ul>
      </details>}
    </>}
  </li>;
}

export default function DeviceMonitoringPage({ onSignedOut }: { onSignedOut: (message: string) => void }) {
  const [devices,setDevices] = useState<Device[]>([]);
  const [selected,setSelected] = useState(() => new URLSearchParams(window.location.search).get("device_id") ?? "");
  const [days,setDays] = useState(7);
  const [kind,setKind] = useState<HistoryKind>("connectivity");
  const [stats,setStats] = useState<MonitoringSummary | null>(null);
  const [items,setItems] = useState<HistoryItem[]>([]);
  const [count,setCount] = useState(20);
  const [hasMore,setHasMore] = useState(false);
  const [loading,setLoading] = useState(true);
  const [loadingHistory,setLoadingHistory] = useState(false);
  const [error,setError] = useState("");
  const [revision,setRevision] = useState(0);
  const refresh = () => setRevision((value) => value + 1);

  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    async function load() {
      try {
        const linked = await fetchDevices();
        const id = selected || linked[0]?.device_id;
        const device = linked.find((value) => value.device_id === id);
        let report: MonitoringSummary | null = null;
        const saved: HistoryItem[] = [];
        let cursor: string | null = null;
        if (device?.consent.first_granted_at) {
          const [summary,page] = await Promise.all([fetchMonitoring(device.device_id,days),
            fetchHistory(device.device_id,kind)]);
          report = summary; saved.push(...page.items); cursor = page.next_cursor;
          while (!cancelled && cursor && saved.length < count) {
            const page = await fetchHistory(device.device_id,kind,cursor);
            saved.push(...page.items); cursor = page.next_cursor;
          }
        }
        if (cancelled) return;
        setDevices(linked); setStats(report); setItems(saved); setHasMore(cursor !== null); setError("");
      } catch (err) {
        if (cancelled) return;
        setDevices([]); setStats(null); setItems([]);
        if (err instanceof ApiError && err.status === 401) onSignedOut("Please log in again.");
        else setError(err instanceof Error ? err.message : "Could not load device monitoring.");
      } finally {
        if (!cancelled) { setLoading(false); setLoadingHistory(false); timer = setTimeout(load,15000); }
      }
    }
    void load();
    return () => { cancelled = true; clearTimeout(timer); };
  },[selected,days,kind,count,revision,onSignedOut]);

  function choose(id: string) {
    setSelected(id); setStats(null); setItems([]); setCount(20); setLoading(true);
    const url = new URL(window.location.href);
    url.searchParams.set("device_id",id);
    window.history.replaceState(null,"",url.pathname + url.search);
  }

  const device = devices.find((value) => value.device_id === selected) ?? (!selected ? devices[0] : undefined);
  return <>
    <div className="page-heading"><div><p className="eyebrow">Device health</p><h2>Monitoring overview</h2>
      <p className="history-caption">Connection history and device-confirmed monitoring activity.</p></div>
      <button className="secondary" onClick={refresh}>Refresh</button></div>
    {error ? <section role="alert" className="account-card"><p className="error">{error}</p>
      <button onClick={refresh}>Try again</button></section> : loading ? <p role="status">Loading monitoring history…</p> : <>
      <div className="monitor-filters">
        <label>Device<select value={device?.device_id ?? ""} onChange={(e) => choose(e.target.value)}>
          {!device && <option value="">Select a device</option>}
          {devices.map((item) => <option key={item.device_id} value={item.device_id}>{item.room} · {item.device_id}</option>)}
        </select></label>
        <label>Statistics window<select value={days} onChange={(e) => setDays(Number(e.target.value))}>
          <option value={1}>Last 24 hours</option><option value={7}>Last 7 days</option>
          <option value={30}>Last 30 days</option><option value={90}>Last 90 days</option>
        </select></label>
      </div>
      {!device ? <section className="account-card"><h3>No device available</h3><p>Choose a linked device or link one on the dashboard.</p>
        <a href="/">Go to dashboard</a></section> : <>
        <section className="account-card"><h3>{device.room}</h3><DeviceStatus device={device} />
          <ConsentStatus consent={device.consent} />
          <DeviceControls device={device} onChanged={refresh} onSignedOut={onSignedOut} />
        </section>
        {!device.consent.first_granted_at ? <p role="status">History becomes available after initial monitoring consent.</p> : stats && <>
          <dl className="metric-grid">
            <div><dt>Estimated uptime</dt><dd>{stats.stats.uptime_percent === null ? "Unknown" : `${stats.stats.uptime_percent}%`}</dd></div>
            <div><dt>Connection interruptions</dt><dd>{stats.stats.interruptions}</dd></div>
            <div><dt>Estimated offline time</dt><dd>{Math.round(stats.stats.offline_seconds / 60)} min</dd></div>
            <div><dt>Unobserved time</dt><dd>{Math.round(stats.stats.unknown_seconds / 60)} min</dd></div>
          </dl>
          <p className="history-caption">Statistics since {new Date(stats.stats.window_start).toLocaleString()}.
            Uptime estimates communication availability using check-ins; unknown time is excluded.
            History began {new Date(stats.tracking_started_at).toLocaleString()}.</p>
          <section className="account-card" aria-busy={loadingHistory}>
            <label>History category<select value={kind} onChange={(e) => {
              setKind(e.target.value as HistoryKind); setCount(20); setItems([]); setHasMore(false);
              setLoadingHistory(true);
            }}>{Object.entries(labels).map(([value,label]) => <option key={value} value={value}>{label}</option>)}</select></label>
            <h3>{labels[kind]} history</h3>
            <p className="history-caption">Newest records first. Times use your local timezone.
              {kind === "notifications" && " Read-only caregivers see their own email submissions."}</p>
            {loadingHistory && <p role="status">Loading history records…</p>}
            {items.length ? <ol className="timeline">{items.map((item) =>
              <HistoryEntry key={item.id} item={item} kind={kind} />)}</ol>
              : !loadingHistory && <p role="status">No {labels[kind].toLowerCase()} records yet.</p>}
            {hasMore && <button className="secondary" disabled={loadingHistory} onClick={() => {
              setLoadingHistory(true); setCount((value) => value + 20);
            }}>{loadingHistory ? "Loading older records…" : "Load older records"}</button>}
          </section>
        </>}
      </>}
    </>}
  </>;
}
