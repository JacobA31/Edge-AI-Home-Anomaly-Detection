import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import * as client from "../src/api/client";
import * as devices from "../src/api/devices";
import * as monitoring from "../src/api/monitoring";
import AlertHistoryPage from "../src/components/AlertHistoryPage";
import DeviceControls from "../src/components/DeviceControls";
import DeviceMonitoringPage, { HistoryEntry } from "../src/components/DeviceMonitoringPage";

const device: devices.Device = {
  device_id: "test-pi",room: "Living room",role: "trusted_caregiver",connection_status: "online",
  last_seen_at: "2026-11-28T12:00:00Z",monitoring_state: "muted",monitoring_updated_at: "2026-11-28T12:00:00Z",
  physical_muted: false,offline_after_seconds: 270,controls_configured: true,latest_command: null,
  consent: { state: "granted",version: 1,updated_at: "2026-11-28T12:00:00Z",disclosure_version: "v1",
    first_granted_at: "2026-11-28T12:00:00Z",monitoring_allowed: true,device_confirmed: true },
};
const summary: monitoring.MonitoringSummary = {
  tracking_started_at: "2026-11-28T12:00:00Z",basis: "heartbeat_estimate",
  stats: { online_seconds: 75,offline_seconds: 25,unknown_seconds: 0,uptime_percent: 75,interruptions: 1,
    window_start: "2026-11-28T12:00:00Z",window_end: "2026-11-28T12:02:00Z" },
};

beforeEach(() => {
  window.history.replaceState(null,"","/devices");
  vi.spyOn(devices,"fetchDevices").mockResolvedValue([device]);
  vi.spyOn(monitoring,"fetchMonitoring").mockResolvedValue(summary);
  vi.spyOn(monitoring,"fetchHistory").mockResolvedValue({ items: [],next_cursor: null });
});
afterEach(() => { cleanup(); vi.restoreAllMocks(); });

describe("device monitoring",() => {
  it("loads statistics and explains inferred disconnections",async () => {
    vi.mocked(monitoring.fetchHistory).mockResolvedValue({ items: [{ id: 1,status: "offline",
      source: "heartbeat_timeout",changed_at: "2026-11-28T12:00:00Z" }],next_cursor: null });
    render(<DeviceMonitoringPage onSignedOut={vi.fn()} />);
    expect(screen.getByRole("status").textContent).toContain("Loading");
    await screen.findByText("75%");
    expect(screen.getByText(/Inferred from missing check-ins/)).toBeTruthy();
    fireEvent.change(screen.getByLabelText("History category"),{ target: { value: "logs" } });
    await waitFor(() => expect(monitoring.fetchHistory).toHaveBeenCalledWith("test-pi","logs"));
  });

  it("offers a retry after an error",async () => {
    vi.mocked(devices.fetchDevices).mockRejectedValueOnce(new Error("Connection failed"));
    render(<DeviceMonitoringPage onSignedOut={vi.fn()} />);
    await screen.findByText("Connection failed");
    fireEvent.click(screen.getByText("Try again"));
    await screen.findByText("75%");
  });

  it("shows an empty state for an unlinked account",async () => {
    vi.mocked(devices.fetchDevices).mockResolvedValue([]);
    render(<DeviceMonitoringPage onSignedOut={vi.fn()} />);
    await screen.findByText("No device available");
    expect(monitoring.fetchHistory).not.toHaveBeenCalled();
  });

  it("does not load history before initial consent",async () => {
    vi.mocked(devices.fetchDevices).mockResolvedValue([{ ...device,consent: { ...device.consent,first_granted_at: null } }]);
    render(<DeviceMonitoringPage onSignedOut={vi.fn()} />);
    await screen.findByText("History becomes available after initial monitoring consent.");
    expect(monitoring.fetchHistory).not.toHaveBeenCalled();
  });

  it("ends the session on unauthorized access",async () => {
    const signedOut = vi.fn();
    vi.mocked(devices.fetchDevices).mockRejectedValue(new client.ApiError(401,"please log in"));
    render(<DeviceMonitoringPage onSignedOut={signedOut} />);
    await waitFor(() => expect(signedOut).toHaveBeenCalled());
  });

  it("distinguishes email acceptance from delivery",() => {
    render(<ol><HistoryEntry kind="notifications" item={{ id: 1,status: "sent",delivery_mode: "smtp",attempt_count: 1 }} /></ol>);
    expect(screen.getByText(/inbox delivery is not confirmed/)).toBeTruthy();
  });
});

describe("monitoring controls",() => {
  it("keeps physical mute and withdrawn consent from being overridden",() => {
    const { rerender } = render(<DeviceControls device={{ ...device,physical_muted: true }}
      onChanged={vi.fn()} onSignedOut={vi.fn()} />);
    expect((screen.getByText("Resume monitoring") as HTMLButtonElement).disabled).toBe(true);
    rerender(<DeviceControls device={{ ...device,consent: { ...device.consent,monitoring_allowed: false } }}
      onChanged={vi.fn()} onSignedOut={vi.fn()} />);
    expect((screen.getByText("Resume monitoring") as HTMLButtonElement).disabled).toBe(true);
  });

  it("hides write controls from read-only caregivers",() => {
    render(<DeviceControls device={{ ...device,role: "caregiver" }} onChanged={vi.fn()} onSignedOut={vi.fn()} />);
    expect(screen.queryByRole("button")).toBeNull();
  });
});

it("sends alert filters to the API instead of filtering a single page",async () => {
  const fetch = vi.spyOn(client,"fetchAlerts").mockResolvedValue({ events: [],next_cursor: null });
  render(<AlertHistoryPage onSignedOut={vi.fn()} />);
  await screen.findByText("Your saved alerts will appear here.");
  fireEvent.change(screen.getByLabelText("Alert type"),{ target: { value: "fall" } });
  await waitFor(() => expect(fetch).toHaveBeenLastCalledWith(20,undefined,"",{ type: "fall",since: "",until: "" }));
});
