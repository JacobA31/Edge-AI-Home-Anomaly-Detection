import { useCallback, useEffect, useState } from "react";

import { currentAccount, logout } from "./api/auth";
import type { Account } from "./api/auth";
import { ApiError } from "./api/client";
import AccountPanel from "./components/AccountPanel";
import AuthForm from "./components/AuthForm";
import AlertHistoryPage from "./components/AlertHistoryPage";
import DeviceDashboard from "./components/DeviceDashboard";
import ConsentPage from "./components/ConsentPage";
import DeviceMonitoringPage from "./components/DeviceMonitoringPage";
import "./App.css";

function CaregiverApp() {
  const historyPage = window.location.pathname.replace(/\/$/, "") === "/history";
  const monitoringPage = window.location.pathname.replace(/\/$/,"") === "/devices";
  const [user, setUser] = useState<Account | null>(null);
  const [checking, setChecking] = useState(true);
  const [sessionError, setSessionError] = useState("");
  const [notice, setNotice] = useState("");
  const [showAccount, setShowAccount] = useState(false);
  const [loggingOut, setLoggingOut] = useState(false);

  useEffect(() => {
    let cancelled = false;
    currentAccount()
      .then((account) => { if (!cancelled) setUser(account); })
      .catch((err) => {
        if (!cancelled && !(err instanceof ApiError && err.status === 401)) {
          setSessionError(err instanceof Error ? err.message : "Could not check your login.");
        }
      })
      .finally(() => { if (!cancelled) setChecking(false); });
    return () => { cancelled = true; };
  }, []);

  const signedOut = useCallback((message: string) => {
    setUser(null); setShowAccount(false); setNotice(message); setSessionError("");
  }, []);

  async function signOut() {
    setLoggingOut(true); setSessionError("");
    try {
      await logout();
      signedOut("You have been logged out.");
    } catch (err) {
      setSessionError(err instanceof Error ? err.message : "Could not log out. Please try again.");
    } finally { setLoggingOut(false); }
  }

  return (
    <main id="main-content">
      <a className="skip-link" href="#page-content">Skip to content</a>
      <header className="app-header"><div className="brand"><span className="brand-mark" aria-hidden="true">E3</span>
        <div><p className="eyebrow">Caregiver workspace</p><h1>Home monitoring</h1></div></div>
        <a href="/consent" className="button-link">Monitoring consent</a></header>
      {sessionError && <p className="error" role="alert">{sessionError}</p>}
      {checking ? <p role="status">Checking your login…</p> : !user ? (
        <AuthForm notice={notice} onLogin={(account) => {
          setUser(account); setNotice(""); setSessionError("");
        }} />
      ) : (
        <>
          <div className="account-toolbar">
            <p>Signed in as <strong>{user.display_name}</strong></p>
            <button className="secondary" onClick={() => setShowAccount(!showAccount)}>
              {showAccount ? `Back to ${historyPage ? "alert history" : "dashboard"}` : "My account"}
            </button>
            <button onClick={signOut} disabled={loggingOut}>{loggingOut ? "Logging out…" : "Log out"}</button>
          </div>
          <nav className="page-navigation" aria-label="Main navigation">
            <a href="/" aria-current={!historyPage && !monitoringPage ? "page" : undefined}>Dashboard</a>
            <a href="/devices" aria-current={monitoringPage ? "page" : undefined}>Device monitoring</a>
            <a href="/history" aria-current={historyPage ? "page" : undefined}>Alert history</a>
          </nav>
          <div id="page-content" tabIndex={-1}>{showAccount ? <AccountPanel key={user.account_id} user={user} onUpdate={(updated) => {
            setUser((previous) => previous?.account_id === updated.account_id ? updated : previous);
          }}
            onSignedOut={signedOut} /> : historyPage ? <AlertHistoryPage onSignedOut={signedOut} />
              : monitoringPage ? <DeviceMonitoringPage onSignedOut={signedOut} />
                : <DeviceDashboard onSignedOut={signedOut} />}</div>
        </>
      )}
      <footer className="app-footer">E3 capstone prototype · Supports caregiver review · No automatic emergency calls</footer>
    </main>
  );
}

export default function App() {
  if (window.location.pathname.replace(/\/$/, "") === "/consent") {
    return <main><h1>E3 Monitoring Consent</h1><ConsentPage /></main>;
  }
  return <CaregiverApp />;
}
