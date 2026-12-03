import { FormEvent, useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, ApiError, VisitDetail as Detail } from "../api";

const pct = (value: number | undefined) => (value === undefined ? "—" : `${(value * 100).toFixed(1)}%`);

export default function VisitDetail() {
  const { visitId } = useParams();
  const id = Number(visitId);
  const [visit, setVisit] = useState<Detail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [overlay, setOverlay] = useState<string | null>(null);
  const [decision, setDecision] = useState("agree");
  const [notes, setNotes] = useState("");
  const [reviewError, setReviewError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const load = () =>
    api
      .visit(id)
      .then(setVisit)
      .catch((err) => setError(err.message));

  useEffect(() => {
    load();
  }, [id]);

  useEffect(() => {
    if (!visit) return;
    if (visit.status !== "queued" && visit.status !== "running") return;
    const timer = setInterval(load, 2000);
    return () => clearInterval(timer);
  }, [visit?.status, id]);

  useEffect(() => {
    if (!visit?.features?.overlay_path) return;
    let url: string | null = null;
    api
      .overlayUrl(id)
      .then((value) => {
        url = value;
        setOverlay(value);
      })
      .catch(() => setOverlay(null));
    return () => {
      if (url) URL.revokeObjectURL(url);
    };
  }, [visit?.features?.overlay_path, id]);

  const submitReview = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setReviewError(null);
    try {
      await api.review(id, decision, notes);
      setNotes("");
      await load();
    } catch (err) {
      setReviewError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  if (error && !visit) return <div className="alert error">{error}</div>;
  if (!visit) return <p className="muted">Loading…</p>;

  const prediction = visit.prediction;

  return (
    <>
      <p className="crumbs">
        <Link to="/">Patients</Link> / <Link to={`/patients/${visit.patient_id}`}>patient</Link> /{" "}
        {visit.visit_date}
      </p>
      <div className="page-head">
        <div>
          <h1>Visit {visit.visit_date}</h1>
          <p className="muted">
            status <span className={`pill ${visit.status}`}>{visit.status}</span>
            {visit.features ? ` · volumes from ${visit.features.volume_source}` : ""}
          </p>
        </div>
      </div>

      {error && <div className="alert error">{error}</div>}

      {visit.status !== "ready" && (
        <div className="card empty">
          {visit.status === "failed" ? (
            <>Analysis failed: {visit.error ?? "unknown error"}</>
          ) : (
            <>Queued for scoring. This page refreshes itself while the job runs.</>
          )}
        </div>
      )}

      {prediction && (
        <>
          <div className="row">
            <div className="card">
              <h2>Stage</h2>
              <p className="big">{prediction.stage_label}</p>
              <div className="bars">
                {Object.entries(prediction.stage_probabilities).map(([label, value]) => (
                  <div key={label} className="bar-row">
                    <span>{label}</span>
                    <div className="bar">
                      <div style={{ width: `${Math.max(2, value * 100)}%` }} />
                    </div>
                    <span className="mono">{pct(value)}</span>
                  </div>
                ))}
              </div>
              <p className="muted small">
                Review status: <strong>{prediction.review_status}</strong>
              </p>
            </div>

            <div className="card">
              <h2>Forward risk</h2>
              {prediction.risk.available ? (
                <>
                  <p className="muted small">
                    Probability of a CDR increase within each horizon, from this visit's baseline.
                  </p>
                  <div className="bars">
                    {Object.entries(prediction.risk.probability ?? {}).map(([horizon, value]) => (
                      <div key={horizon} className="bar-row">
                        <span>{horizon} y</span>
                        <div className="bar">
                          <div style={{ width: `${Math.max(2, value * 100)}%` }} />
                        </div>
                        <span className="mono">{prediction.risk.display?.[horizon] ?? pct(value)}</span>
                      </div>
                    ))}
                  </div>
                </>
              ) : (
                <p className="muted">{prediction.risk.reason ?? "Not available for this visit."}</p>
              )}
            </div>
          </div>

          <div className="card">
            <h2>Interval judgement</h2>
            {prediction.interval_progression?.available ? (
              <>
                <p>
                  <strong>{prediction.interval_progression.decision}</strong> ·{" "}
                  {pct(prediction.interval_progression.probability)} against threshold{" "}
                  {prediction.interval_progression.threshold} · {prediction.interval_progression.interval_years?.toFixed(2)}{" "}
                  years
                </p>
                {prediction.interval_progression.definition && (
                  <p className="muted small">{prediction.interval_progression.definition}</p>
                )}
              </>
            ) : (
              <p className="muted">
                {prediction.interval_progression?.reason ?? "Not available for this visit."}
              </p>
            )}
          </div>

          {visit.features && (
            <div className="card">
              <h2>Measured features</h2>
              <table className="table tight">
                <tbody>
                  <tr>
                    <td>Hippocampus</td>
                    <td className="mono">{visit.features.hippocampus_mm3.toFixed(0)} mm³</td>
                    <td>Ventricles</td>
                    <td className="mono">{visit.features.ventricles_mm3.toFixed(0)} mm³</td>
                  </tr>
                  <tr>
                    <td>Entorhinal</td>
                    <td className="mono">{visit.features.entorhinal_mm3.toFixed(0)} mm³</td>
                    <td>ICV</td>
                    <td className="mono">
                      {visit.features.icv_mm3 ? `${visit.features.icv_mm3.toFixed(0)} mm³` : "—"}
                    </td>
                  </tr>
                  <tr>
                    <td>MMSE</td>
                    <td className="mono">{visit.features.mmse}</td>
                    <td>Age at visit</td>
                    <td className="mono">{visit.features.age_at_visit}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          )}

          {prediction.explanation?.stage?.top && (
            <div className="card">
              <h2>Why this stage</h2>
              <p className="muted small">
                Exact TreeSHAP contributions to the predicted class, in log-odds. Positive pushes towards
                the label, negative away from it.
              </p>
              <table className="table tight">
                <tbody>
                  {prediction.explanation.stage.top.map((item) => (
                    <tr key={item.feature}>
                      <td>{item.label}</td>
                      <td className="mono muted">{item.feature}</td>
                      <td className={item.contribution >= 0 ? "pos mono" : "neg mono"}>
                        {item.contribution >= 0 ? "+" : ""}
                        {item.contribution.toFixed(3)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {prediction.explanation?.change?.top && (
            <div className="card">
              <h2>What moved since baseline</h2>
              <p className="muted small">
                Change in log partial hazard {prediction.explanation.change.log_hazard_change?.toFixed(3)}{" "}
                ({prediction.explanation.change.direction}). Positive features pushed risk up.
              </p>
              <table className="table tight">
                <tbody>
                  {prediction.explanation.change.top.map((item) => (
                    <tr key={item.feature}>
                      <td>{item.label}</td>
                      <td className={item.contribution >= 0 ? "pos mono" : "neg mono"}>
                        {item.contribution >= 0 ? "+" : ""}
                        {item.contribution.toFixed(3)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {prediction.progression?.reliable && (
            <div className="card">
              <h2>Volume change since baseline</h2>
              <p className="muted small">
                {(prediction.progression.interval_years as number)?.toFixed(2)} years · fastest change:{" "}
                <strong>{prediction.progression.fastest_structure as string}</strong>
              </p>
              <table className="table tight">
                <tbody>
                  {((prediction.progression.structures ?? []) as any[]).map((row) => (
                    <tr key={row.structure}>
                      <td>{row.structure}</td>
                      <td className={row.change_pct <= 0 ? "neg mono" : "pos mono"}>
                        {row.change_pct.toFixed(2)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {prediction.flags.length > 0 && (
            <div className="card">
              <h2>Flags</h2>
              <ul className="flags">
                {prediction.flags.map((flag, index) => (
                  <li key={index} className={flag.level ?? "info"}>
                    <span className="mono">{flag.code}</span> {flag.message}
                  </li>
                ))}
              </ul>
            </div>
          )}

          {overlay ? (
            <div className="card">
              <h2>ROI overlay</h2>
              <img className="overlay" src={overlay} alt="Segmentation overlay for this visit" />
            </div>
          ) : (
            visit.features?.overlay_error && (
              <div className="alert warn">Overlay unavailable: {visit.features.overlay_error}</div>
            )
          )}

          <div className="card">
            <h2>Clinician review</h2>
            {visit.reviews.length > 0 && (
              <ul className="reviews">
                {visit.reviews.map((review) => (
                  <li key={review.id}>
                    <strong>{review.decision}</strong> · {new Date(review.created_at).toLocaleString()}
                    {review.notes ? ` — ${review.notes}` : ""}
                  </li>
                ))}
              </ul>
            )}
            <form onSubmit={submitReview} className="review-form">
              <label>
                Decision
                <select value={decision} onChange={(e) => setDecision(e.target.value)}>
                  <option value="agree">agree</option>
                  <option value="disagree">disagree</option>
                  <option value="uncertain">uncertain</option>
                </select>
              </label>
              <label>
                Notes
                <input value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="optional" />
              </label>
              <button className="primary" disabled={busy || visit.status !== "ready"}>
                Record review
              </button>
            </form>
            {reviewError && <div className="alert error">{reviewError}</div>}
          </div>
        </>
      )}
    </>
  );
}
