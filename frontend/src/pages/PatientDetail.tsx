import { FormEvent, useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, ApiError, Patient, Visit } from "../api";

const today = () => new Date().toISOString().slice(0, 10);
const BLANK = { visit_date: today(), mmse: "27", hippocampus_mm3: "", ventricles_mm3: "", entorhinal_mm3: "", icv_mm3: "" };

export default function PatientDetail() {
  const { patientId } = useParams();
  const id = Number(patientId);
  const navigate = useNavigate();
  const [patient, setPatient] = useState<Patient | null>(null);
  const [visits, setVisits] = useState<Visit[]>([]);
  const [form, setForm] = useState({ ...BLANK });
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const loadVisits = () => api.visits(id).then(setVisits);

  useEffect(() => {
    api.patient(id).then(setPatient).catch((err) => setError(err.message));
    loadVisits().catch((err) => setError(err.message));
  }, [id]);

  useEffect(() => {
    if (!visits.some((visit) => visit.status === "queued" || visit.status === "running")) return;
    const timer = setInterval(() => loadVisits().catch(() => undefined), 2500);
    return () => clearInterval(timer);
  }, [visits]);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const visit = await api.createVisit(id, {
        visit_date: form.visit_date,
        mmse: Number(form.mmse),
        hippocampus_mm3: Number(form.hippocampus_mm3),
        ventricles_mm3: Number(form.ventricles_mm3),
        entorhinal_mm3: Number(form.entorhinal_mm3),
        icv_mm3: form.icv_mm3 ? Number(form.icv_mm3) : null,
      });
      setForm({ ...BLANK });
      await loadVisits();
      navigate(`/visits/${visit.id}`);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  if (!patient) return <p className="muted">Loading…</p>;

  return (
    <>
      <p className="crumbs">
        <Link to="/">Patients</Link> / {patient.mrn}
      </p>
      <div className="page-head">
        <div>
          <h1>
            {patient.first_name} {patient.last_name}
          </h1>
          <p className="muted">
            {patient.sex === "F" ? "Female" : "Male"}
            {patient.date_of_birth ? ` · born ${patient.date_of_birth}` : ""} · {patient.education_years} y
            education
          </p>
        </div>
      </div>

      {error && <div className="alert error">{error}</div>}

      <h2>Visits</h2>
      {visits.length === 0 ? (
        <div className="card empty">No visits recorded yet.</div>
      ) : (
        <table className="table">
          <thead>
            <tr>
              <th>Date</th>
              <th>Status</th>
              <th>Source</th>
              <th>Scan</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {visits.map((visit, index) => (
              <tr key={visit.id}>
                <td>{visit.visit_date}</td>
                <td>
                  <span className={`pill ${visit.status}`}>{visit.status}</span>
                </td>
                <td>{index === 0 ? "baseline" : "follow-up"}</td>
                <td className="muted">{visit.scan_filename ?? "—"}</td>
                <td className="right">
                  <Link to={`/visits/${visit.id}`}>open</Link>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      <form className="card" onSubmit={submit}>
        <h2>Add a visit (volumes entered manually)</h2>
        <p className="muted">
          Volumes in mm³ from the segmentation. ICV may be left blank only when the extraction supplied
          MaskVol.
        </p>
        <div className="grid">
          <label>
            Visit date
            <input
              type="date"
              value={form.visit_date}
              onChange={(e) => setForm({ ...form, visit_date: e.target.value })}
              required
            />
          </label>
          <label>
            MMSE
            <input
              type="number"
              min={0}
              max={30}
              value={form.mmse}
              onChange={(e) => setForm({ ...form, mmse: e.target.value })}
              required
            />
          </label>
          <label>
            Hippocampus (mm³)
            <input
              type="number"
              value={form.hippocampus_mm3}
              onChange={(e) => setForm({ ...form, hippocampus_mm3: e.target.value })}
              placeholder="7000"
              required
            />
          </label>
          <label>
            Ventricles (mm³)
            <input
              type="number"
              value={form.ventricles_mm3}
              onChange={(e) => setForm({ ...form, ventricles_mm3: e.target.value })}
              placeholder="40000"
              required
            />
          </label>
          <label>
            Entorhinal (mm³)
            <input
              type="number"
              value={form.entorhinal_mm3}
              onChange={(e) => setForm({ ...form, entorhinal_mm3: e.target.value })}
              placeholder="3000"
              required
            />
          </label>
          <label>
            ICV (mm³)
            <input
              type="number"
              value={form.icv_mm3}
              onChange={(e) => setForm({ ...form, icv_mm3: e.target.value })}
              placeholder="1450000"
            />
          </label>
        </div>
        <button className="primary" disabled={busy}>
          {busy ? "Queuing…" : "Add and score"}
        </button>
      </form>
    </>
  );
}
