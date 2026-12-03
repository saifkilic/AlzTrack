import { FormEvent, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, ApiError, Patient } from "../api";

const EMPTY = {
  mrn: "",
  first_name: "",
  last_name: "",
  date_of_birth: "",
  sex: "F",
  education_years: "12",
};

export default function Patients() {
  const [patients, setPatients] = useState<Patient[]>([]);
  const [form, setForm] = useState({ ...EMPTY });
  const [adding, setAdding] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const load = () =>
    api
      .patients()
      .then(setPatients)
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));

  useEffect(() => {
    load();
  }, []);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setError(null);
    try {
      await api.createPatient({
        mrn: form.mrn,
        first_name: form.first_name,
        last_name: form.last_name,
        date_of_birth: form.date_of_birth || null,
        sex: form.sex,
        education_years: Number(form.education_years),
      });
      setForm({ ...EMPTY });
      setAdding(false);
      load();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    }
  };

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Patients</h1>
          <p className="muted">{patients.length} in this workspace</p>
        </div>
        <button className="primary" onClick={() => setAdding(!adding)}>
          {adding ? "Cancel" : "New patient"}
        </button>
      </div>

      {error && <div className="alert error">{error}</div>}

      {adding && (
        <form className="card" onSubmit={submit}>
          <h2>Register a patient</h2>
          <div className="grid">
            <label>
              MRN
              <input value={form.mrn} onChange={(e) => setForm({ ...form, mrn: e.target.value })} required />
            </label>
            <label>
              First name
              <input
                value={form.first_name}
                onChange={(e) => setForm({ ...form, first_name: e.target.value })}
                required
              />
            </label>
            <label>
              Last name
              <input
                value={form.last_name}
                onChange={(e) => setForm({ ...form, last_name: e.target.value })}
                required
              />
            </label>
            <label>
              Date of birth
              <input
                type="date"
                value={form.date_of_birth}
                onChange={(e) => setForm({ ...form, date_of_birth: e.target.value })}
              />
            </label>
            <label>
              Sex
              <select value={form.sex} onChange={(e) => setForm({ ...form, sex: e.target.value })}>
                <option value="F">Female</option>
                <option value="M">Male</option>
              </select>
            </label>
            <label>
              Education (years)
              <input
                type="number"
                min={0}
                max={30}
                value={form.education_years}
                onChange={(e) => setForm({ ...form, education_years: e.target.value })}
              />
            </label>
          </div>
          <button className="primary">Create patient</button>
        </form>
      )}

      {loading ? (
        <p className="muted">Loading…</p>
      ) : patients.length === 0 ? (
        <div className="card empty">No patients yet. Add one to start recording visits.</div>
      ) : (
        <table className="table">
          <thead>
            <tr>
              <th>MRN</th>
              <th>Name</th>
              <th>Sex</th>
              <th>Born</th>
              <th>Education</th>
            </tr>
          </thead>
          <tbody>
            {patients.map((patient) => (
              <tr key={patient.id}>
                <td className="mono">{patient.mrn}</td>
                <td>
                  <Link to={`/patients/${patient.id}`}>
                    {patient.last_name}, {patient.first_name}
                  </Link>
                </td>
                <td>{patient.sex}</td>
                <td>{patient.date_of_birth ?? "—"}</td>
                <td>{patient.education_years} y</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </>
  );
}
