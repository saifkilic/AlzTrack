import { useEffect, useState } from "react";
import { Navigate, Route, Routes, useNavigate } from "react-router-dom";
import { api, getToken, setToken, User } from "./api";
import Login from "./pages/Login";
import Patients from "./pages/Patients";
import PatientDetail from "./pages/PatientDetail";
import VisitDetail from "./pages/VisitDetail";

export default function App() {
  const [user, setUser] = useState<User | null>(null);
  const [checking, setChecking] = useState(Boolean(getToken()));
  const navigate = useNavigate();

  useEffect(() => {
    if (!getToken()) {
      setChecking(false);
      return;
    }
    api
      .me()
      .then(setUser)
      .catch(() => setToken(null))
      .finally(() => setChecking(false));
  }, []);

  const logout = () => {
    setToken(null);
    setUser(null);
    navigate("/login");
  };

  if (checking) return <div className="centre muted">Checking session…</div>;

  return (
    <>
      {user && (
        <header className="topbar">
          <div className="brand">
            AlzTrack<span>clinical assistant</span>
          </div>
          <div className="who">
            {user.full_name || user.email} · {user.role}
            <button className="link" onClick={logout}>
              sign out
            </button>
          </div>
        </header>
      )}
      <main className="page">
        <Routes>
          <Route
            path="/login"
            element={user ? <Navigate to="/" replace /> : <Login onLogin={setUser} />}
          />
          <Route path="/" element={user ? <Patients /> : <Navigate to="/login" replace />} />
          <Route
            path="/patients/:patientId"
            element={user ? <PatientDetail /> : <Navigate to="/login" replace />}
          />
          <Route
            path="/visits/:visitId"
            element={user ? <VisitDetail /> : <Navigate to="/login" replace />}
          />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
    </>
  );
}
