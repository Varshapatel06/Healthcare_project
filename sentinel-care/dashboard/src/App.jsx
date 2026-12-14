import { useEffect, useMemo, useState } from "react";
import "./App.css";

const initialPatients = [
  {
    id: "P1", bed: "Bed 01", name: "Patient 01", status: "NORMAL",
    face: 24, movement: 18, sound: 12, baseline: "Ready",
    duration: 0, reasons: [],
  },
  {
    id: "P2", bed: "Bed 02", name: "Patient 02", status: "ALERT",
    face: 89, movement: 82, sound: 76, baseline: "Ready",
    duration: 7,
    reasons: [
      "Facial grimacing above baseline",
      "Restless hand movement",
      "Moaning-like sound detected",
    ],
  },
];

const scenarios = ["NORMAL", "WATCH", "ALERT", "NEEDS BASELINE", "UNAVAILABLE"];
const scenarioData = {
  NORMAL: { face: 24, movement: 18, sound: 12, duration: 0, reasons: [] },
  WATCH: {
    face: 55, movement: 62, sound: 30, duration: 4,
    reasons: ["Movement above personal baseline"],
  },
  ALERT: {
    face: 89, movement: 82, sound: 76, duration: 7,
    reasons: [
      "Facial grimacing above baseline",
      "Restless hand movement",
      "Moaning-like sound detected",
    ],
  },
  "NEEDS BASELINE": { face: 0, movement: 0, sound: 0, duration: 0, reasons: [] },
  UNAVAILABLE: { face: null, movement: 35, sound: null, duration: 0, reasons: [] },
};

const navItems = [
  { id: "ward", icon: "▦", label: "Ward overview" },
  { id: "monitoring", icon: "◉", label: "Patient monitoring" },
  { id: "history", icon: "◷", label: "Alert history" },
];

function StatusBadge({ status }) {
  const styles = {
    NORMAL: "normal",
    WATCH: "watch",
    ALERT: "alert",
    "NEEDS BASELINE": "baseline",
  };
  return <span className={`status-badge ${styles[status] || "watch"}`}>{status || "UNKNOWN"}</span>;
}

function Signal({ name, value, threshold }) {
  const unavailable = value == null;
  return (
    <div className="signal">
      <div className="signal-heading">
        <span>{name}</span>
        <strong>{unavailable ? "Unavailable" : `${value}/100`}</strong>
      </div>
      <div className="signal-track">
        {!unavailable && (
          <>
            <div className="signal-fill" style={{ width: `${Math.max(0, Math.min(100, value))}%` }} />
            <div className="threshold" style={{ left: `${threshold}%` }} />
          </>
        )}
      </div>
      <small>{unavailable ? "Signal cannot be read" : `Personal threshold: ${threshold}`}</small>
    </div>
  );
}

function formatTime(date) {
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

export default function App() {
  const [patients, setPatients] = useState(initialPatients);
  const [selectedId, setSelectedId] = useState("P2");
  const [simulationBed, setSimulationBed] = useState("P2");
  const [scenario, setScenario] = useState("ALERT");
  const [feedback, setFeedback] = useState("");
  const [activePage, setActivePage] = useState("ward");
  const [baselineSeconds, setBaselineSeconds] = useState(0);
  const [history, setHistory] = useState([
    {
      id: 1, patientId: "P2", bed: "Bed 02", status: "ALERT",
      message: "Initial demonstration alert loaded", time: new Date(),
    },
  ]);

  const selected = patients.find((p) => p.id === selectedId) || patients[0];
  const alertPatients = patients.filter((p) => p.status === "ALERT");
  const watchPatients = patients.filter((p) => p.status === "WATCH");
  const baselinePatients = patients.filter((p) => p.status === "NEEDS BASELINE");

  useEffect(() => {
    if (baselineSeconds <= 0) return undefined;
    const timer = window.setInterval(() => {
      setBaselineSeconds((seconds) => Math.max(0, seconds - 1));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [baselineSeconds]);

  useEffect(() => {
    if (baselineSeconds !== 0) return;
    setPatients((current) =>
      current.map((p) =>
        p.baseline === "Recording..."
          ? { ...p, baseline: "Ready", status: "NORMAL", face: 20, movement: 18, sound: 15, duration: 0, reasons: [] }
          : p
      )
    );
  }, [baselineSeconds]);

  function addHistory(patient, status, message) {
    setHistory((current) => [
      {
        id: Date.now() + Math.random(),
        patientId: patient.id,
        bed: patient.bed,
        status,
        message,
        time: new Date(),
      },
      ...current,
    ]);
  }

  function changeScenario(nextScenario) {
    const target = patients.find((p) => p.id === simulationBed);
    const next = scenarioData[nextScenario];
    if (!target || !next) return;

    setScenario(nextScenario);
    setFeedback("");
    setPatients((current) =>
      current.map((patient) =>
        patient.id === simulationBed
          ? {
              ...patient,
              status: nextScenario === "UNAVAILABLE" ? "WATCH" : nextScenario,
              ...next,
              baseline: nextScenario === "NEEDS BASELINE" ? "Required" : patient.baseline === "Recording..." ? "Ready" : patient.baseline,
            }
          : patient
      )
    );
    addHistory(
      target,
      nextScenario === "UNAVAILABLE" ? "WATCH" : nextScenario,
      nextScenario === "UNAVAILABLE"
        ? "One or more monitoring signals unavailable"
        : `Scenario changed to ${nextScenario}`
    );
  }

  function sendFeedback(type) {
    setFeedback(type);
    if (type === "Comfortable" || type === "Restless for another reason") {
      setPatients((current) =>
        current.map((p) =>
          p.id === selectedId
            ? {
                ...p,
                face: p.face == null ? null : Math.max(0, p.face - 8),
                movement: Math.max(0, p.movement - 8),
                sound: p.sound == null ? null : Math.max(0, p.sound - 8),
              }
            : p
        )
      );
    }
    addHistory(selected, selected.status, `Caregiver feedback: ${type}`);
  }

  function startBaseline() {
    setBaselineSeconds(5);
    setFeedback("");
    setPatients((current) =>
      current.map((p) =>
        p.id === selectedId
          ? { ...p, status: "NEEDS BASELINE", baseline: "Recording..." }
          : p
      )
    );
    addHistory(selected, "NEEDS BASELINE", "Caregiver started baseline recording (demo)");
  }

  function selectPatient(patientId) {
    setSelectedId(patientId);
    setActivePage("monitoring");
    setFeedback("");
  }

  const pageTitle = navItems.find((item) => item.id === activePage)?.label || "Ward overview";
  const pageSubtitle = {
    ward: "A clear view of every patient's current wellbeing signals.",
    monitoring: "Review an individual patient's signals and caregiver actions.",
    history: "A local log of alerts and caregiver actions from this demo session.",
  }[activePage];

  const visibleHistory = useMemo(() => history, [history]);

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">✚</div>
          <div>
            <h2>Sentinel<span>Care</span></h2>
            <small>INTELLIGENT CARE MONITORING</small>
          </div>
        </div>

        <div className="nav-label">WORKSPACE</div>
        <nav className="workspace-nav" aria-label="Main navigation">
          {navItems.map((item) => (
            <button
              type="button"
              key={item.id}
              className={`nav-item ${activePage === item.id ? "active" : ""}`}
              onClick={() => setActivePage(item.id)}
            >
              <span className="nav-icon">{item.icon}</span>
              <span>{item.label}</span>
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="connection"><span className="online-dot" /> Demo mode active</div>
          <small>Sentinel Care · M4 Dashboard</small>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <div>
            <p className="eyebrow">CAREGIVER WORKSPACE / WARD 01</p>
            <h1>{pageTitle}</h1>
            <p className="subheading">{pageSubtitle}</p>
          </div>
          <div className="top-actions">
            <span className="live-pill"><span className="online-dot" /> DEMO MODE</span>
            <div className="avatar">CG</div>
          </div>
        </header>

        <section className="summary-grid">
          <div className="summary-card">
            <span>MONITORED BEDS</span>
            <strong>02</strong>
            <small>Simulated patient records</small>
          </div>
          <div className="summary-card">
            <span>NORMAL</span>
            <strong className="green-text">{patients.filter((p) => p.status === "NORMAL").length}</strong>
            <small>Within personal baseline</small>
          </div>
          <div className="summary-card">
            <span>NEEDS ATTENTION</span>
            <strong className="red-text">{alertPatients.length + watchPatients.length}</strong>
            <small>Alert or watch status</small>
          </div>
          <div className="summary-card">
            <span>BASELINE PENDING</span>
            <strong>{baselinePatients.length}</strong>
            <small>Personalisation required</small>
          </div>
        </section>

        {activePage === "ward" && (
          <section className="ward-page">
            <div className="section-heading">
              <div>
                <h2>Patient beds</h2>
                <p>Select a patient to open their monitoring details.</p>
              </div>
              <span className="bed-count">2 BEDS</span>
            </div>

            
<div className="patient-grid patient-bed-list">
  {patients.map((patient) => (
    <button
      type="button"
      key={patient.id}
      className={`patient-card patient-bed-card ${patient.status.toLowerCase().replaceAll(" ", "-")} ${selectedId === patient.id ? "selected" : ""}`}
      onClick={() => selectPatient(patient.id)}
    >
      <div className="bed-card-identity">
        <div className="bed-card-top">
          <span className="bed-label">{patient.bed}</span>
          <StatusBadge status={patient.status} />
        </div>

        <h3>{patient.name}</h3>
        <p className="patient-id">{patient.id} · Individual monitoring</p>
      </div>

      <div className="bed-card-signals">
        <div className="bed-signal">
          <span>FACE</span>
          <strong>{patient.face == null ? "—" : patient.face}</strong>
        </div>
        <div className="bed-signal">
          <span>MOVEMENT</span>
          <strong>{patient.movement == null ? "—" : patient.movement}</strong>
        </div>
        <div className="bed-signal">
          <span>SOUND</span>
          <strong>{patient.sound == null ? "—" : patient.sound}</strong>
        </div>
      </div>

      <div className="bed-card-footer">
        <span>
          {patient.status === "ALERT"
            ? "Attention required"
            : patient.status === "NORMAL"
            ? "Within baseline"
            : patient.status === "WATCH"
            ? "Monitor closely"
            : patient.status === "NEEDS BASELINE"
            ? "Baseline needed"
            : "Signal unavailable"}
        </span>
        <span className="view-patient">View patient ↗</span>
      </div>
    </button>
  ))}
</div>

            <ScenarioSimulator
              patients={patients}
              simulationBed={simulationBed}
              setSimulationBed={setSimulationBed}
              scenario={scenario}
              changeScenario={changeScenario}
            />
          </section>
        )}

        {activePage === "monitoring" && (
          <section className="monitoring-layout">
            <div className="monitoring-list">
              <div className="section-heading">
                <div><h2>Patients</h2><p>Choose a patient to inspect.</p></div>
              </div>
              {patients.map((patient) => (
                <button
                  type="button"
                  key={patient.id}
                  className={`patient-list-item ${selectedId === patient.id ? "selected" : ""}`}
                  onClick={() => { setSelectedId(patient.id); setFeedback(""); }}
                >
                  <span><strong>{patient.bed}</strong><small>{patient.name} · {patient.id}</small></span>
                  <StatusBadge status={patient.status} />
                </button>
              ))}
            </div>
            <PatientDetail
              selected={selected}
              feedback={feedback}
              sendFeedback={sendFeedback}
              startBaseline={startBaseline}
              baselineSeconds={baselineSeconds}
            />
          </section>
        )}

        {activePage === "history" && (
          <section className="history-panel">
            <div className="section-heading">
              <div>
                <h2>Alert & activity history</h2>
                <p>Events generated by the scenario simulator and caregiver feedback.</p>
              </div>
              <span className="bed-count">{visibleHistory.length} EVENTS</span>
            </div>
            {visibleHistory.length === 0 ? (
              <div className="empty-state">No events recorded in this demo session yet.</div>
            ) : (
              <div className="history-list">
                {visibleHistory.map((event) => (
                  <article className="history-item" key={event.id}>
                    <div className={`history-marker ${event.status.toLowerCase().replaceAll(" ", "-")}`} />
                    <div className="history-copy">
                      <div className="history-title-row">
                        <strong>{event.bed} · {event.patientId}</strong>
                        <StatusBadge status={event.status} />
                      </div>
                      <p>{event.message}</p>
                      <small>{formatTime(event.time)}</small>
                    </div>
                  </article>
                ))}
              </div>
            )}
            <p className="demo-note">Demo limitation: this history is held in browser memory and is not connected to a hospital record or backend database.</p>
          </section>
        )}

        {activePage === "ward" && (
          <section className="ward-detail-area">
            <PatientDetail
              selected={selected}
              feedback={feedback}
              sendFeedback={sendFeedback}
              startBaseline={startBaseline}
              baselineSeconds={baselineSeconds}
            />
          </section>
        )}

        <footer>Sentinel Care · Early warning support, not a diagnostic system.</footer>
      </main>
    </div>
  );
}

function ScenarioSimulator({ patients, simulationBed, setSimulationBed, scenario, changeScenario }) {
  return (
    <div className="simulator">
      <div>
        <p className="eyebrow">DEMO CONTROLS</p>
        <h3>Scenario simulator</h3>
        <p>Change a patient's status to test the dashboard. These are simulated values.</p>
      </div>
      <div className="sim-controls">
        <label>
          Patient
          <select value={simulationBed} onChange={(e) => setSimulationBed(e.target.value)}>
            {patients.map((p) => <option key={p.id} value={p.id}>{p.bed} ({p.id})</option>)}
          </select>
        </label>
        <label>
          Scenario
          <select value={scenario} onChange={(e) => changeScenario(e.target.value)}>
            {scenarios.map((s) => <option key={s} value={s}>{s}</option>)}
          </select>
        </label>
      </div>
    </div>
  );
}

function CircularSignal({ name, value, threshold, color }) {
  const safeValue = value == null ? 0 : Math.max(0, Math.min(100, value));
  const circumference = 2 * Math.PI * 48;
  const offset = circumference * (1 - safeValue / 100);

  return (
    <div className="circular-signal">
      <div className="circular-signal-ring">
        <svg viewBox="0 0 120 120" className="signal-svg">
          <circle
            className="signal-ring-track"
            cx="60"
            cy="60"
            r="48"
          />
          <circle
            className="signal-ring-progress"
            cx="60"
            cy="60"
            r="48"
            style={{
              stroke: color,
              strokeDasharray: circumference,
              strokeDashoffset: offset,
            }}
          />
        </svg>

        <div className="signal-ring-value">
          <strong>{value == null ? "—" : value}</strong>
          <span>/100</span>
        </div>
      </div>

      <h4>{name}</h4>
      <span className="signal-threshold">
        Threshold: {threshold}
      </span>
      <span
        className={`signal-state ${value == null ? "unavailable" : value >= threshold ? "elevated" : "within"}`}
      >
        {value == null
          ? "Unavailable"
          : value >= threshold
          ? "Elevated"
          : "Within range"}
      </span>
    </div>
  );
}

function PatientDetail({ selected, feedback, sendFeedback, startBaseline, baselineSeconds }) {
  if (!selected) return <div className="patient-detail">Select a patient to view details.</div>;

  return (
    <aside className="patient-detail">
      <div className="detail-header">
        <div>
          <p className="eyebrow">SELECTED PATIENT</p>
          <h2>{selected.bed}</h2>
          <p>{selected.name} · {selected.id}</p>
        </div>
        <StatusBadge status={selected.status} />
      </div>

      <div className="baseline-row">
        <span>Baseline status</span>
        <strong>{selected.baseline}</strong>
      </div>

      <h3 className="signals-title">Wellbeing signals</h3>

<div className="signal-rings">
  <CircularSignal name="Face" value={selected.face} threshold={50} color="#20BFA5" />
  <CircularSignal name="Movement" value={selected.movement} threshold={45} color="#168F9A" />
  <CircularSignal name="Sound" value={selected.sound} threshold={40} color="#9BCB45" />
</div>

      
      {selected.status === "ALERT" && (
        <div className="alert-box">
          <StatusBadge status="ALERT" />
          <h3>Potential distress signal, not a pain diagnosis</h3>
          <ul>{selected.reasons.map((reason, i) => <li key={i}>{reason}</li>)}</ul>
          <p>Sustained for {selected.duration} seconds</p>
          <strong>Suggested action</strong>
          <p>Check comfort and positioning. Perform a clinical assessment.</p>
        </div>
      )}

      {selected.status !== "ALERT" && (
        <div className="info-box">
          <strong>
            {selected.status === "NORMAL" ? "Signals within baseline" :
              selected.status === "NEEDS BASELINE" ? "Personal baseline needed" :
                selected.status === "WATCH" ? "Signals need review" : "Review current signals"}
          </strong>
          <p>
            {selected.face == null || selected.sound == null
              ? "One or more signals are unavailable. Do not interpret missing signals as normal."
              : "This is a demonstration using simulated data."}
          </p>
        </div>
      )}

      <button className="baseline-button" onClick={startBaseline} disabled={baselineSeconds > 0}>
        {baselineSeconds > 0 ? `Recording baseline · ${baselineSeconds}s` : "＋ Record baseline"}
      </button>

      <div className="feedback-section">
        <h3>Caregiver feedback</h3>
        <p>How would you describe the patient's condition?</p>
        {["Discomfort confirmed", "Comfortable", "Restless for another reason", "Needs clinical assessment"].map((item) => (
          <button
            type="button"
            key={item}
            className={`feedback-button ${feedback === item ? "chosen" : ""}`}
            onClick={() => sendFeedback(item)}
          >
            {item}
          </button>
        ))}
        {feedback && <p className="feedback-message">Feedback selected: {feedback}</p>}
      </div>
    </aside>
  );
}
