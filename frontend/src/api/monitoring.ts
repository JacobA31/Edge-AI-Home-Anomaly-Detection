import { apiRequest } from "./client";

export type HistoryKind = "connectivity" | "monitoring" | "commands" | "notifications" | "logs";

export interface MonitoringSummary {
  tracking_started_at: string;
  basis: "heartbeat_estimate";
  stats: {
    online_seconds: number;
    offline_seconds: number;
    unknown_seconds: number;
    uptime_percent: number | null;
    interruptions: number;
    window_start: string;
    window_end: string;
  };
}

export interface HistoryItem {
  id: number;
  status?: string;
  state?: string;
  source?: string;
  changed_at?: string;
  recorded_at?: string;
  reported_at?: string;
  requested_at?: string;
  delivered_at?: string | null;
  finished_at?: string | null;
  applied?: boolean;
  action?: string;
  code?: string;
  level?: string;
  message?: string;
  delivery_mode?: string;
  attempt_count?: number;
  last_error?: string | null;
  attempts?: { attempt_id: number; status: string; reason: string | null; recorded_at: string }[];
}

export interface HistoryPage { items: HistoryItem[]; next_cursor: string | null }

export function fetchMonitoring(id: string,days: number) {
  return apiRequest<MonitoringSummary>(`/devices/${encodeURIComponent(id)}/monitoring?days=${days}`);
}

export function fetchHistory(id: string,kind: HistoryKind,cursor?: string) {
  const params = new URLSearchParams({ kind,limit: "20" });
  if (cursor) params.set("before",cursor);
  return apiRequest<HistoryPage>(`/devices/${encodeURIComponent(id)}/history?${params}`);
}
