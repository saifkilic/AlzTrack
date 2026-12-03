import { FormEvent, useState } from "react";
import { api, ApiError, setToken, User } from "../api";

export default function Login({ onLogin }: { onLogin: (user: User) => void }) {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [fullName, setFullName] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      if (mode === "register") {
        try {
          await api.register(email, password, fullName);
        } catch (err) {
          // The account may already exist (a retry, or a request that died mid-flight).
          if (!(err instanceof ApiError) || err.status !== 409) throw err;
          setNotice("That email already has an account — signing you in instead.");
        }
      }
      const { access_token } = await api.login(email, password);
      setToken(access_token);
      onLogin(await api.me());
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="auth">
      <form className="card auth-card" onSubmit={submit}>
        <h1>{mode === "login" ? "Sign in" : "Create the first account"}</h1>
        <p className="muted">
          {mode === "login"
            ? "AlzTrack classifies stage and estimates conversion risk for MCI patients."
            : "The first account created becomes the workspace admin."}
        </p>

        {mode === "register" && (
          <label>
            Full name
            <input value={fullName} onChange={(e) => setFullName(e.target.value)} autoComplete="name" />
          </label>
        )}
        <label>
          Email
          <input
            type="email"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            autoComplete="username"
            required
          />
        </label>
        <label>
          Password
          <input
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            autoComplete={mode === "login" ? "current-password" : "new-password"}
            minLength={8}
            required
          />
        </label>

        {error && <div className="alert error">{error}</div>}
        {notice && <div className="alert warn">{notice}</div>}

        <button className="primary" disabled={busy}>
          {busy ? "Working…" : mode === "login" ? "Sign in" : "Register and sign in"}
        </button>
        <button
          type="button"
          className="link"
          onClick={() => {
            setMode(mode === "login" ? "register" : "login");
            setError(null);
          }}
        >
          {mode === "login" ? "No account yet? Register" : "Already registered? Sign in"}
        </button>
      </form>
    </div>
  );
}
