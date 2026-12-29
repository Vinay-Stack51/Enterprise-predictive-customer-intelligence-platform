import { useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";

export default function LoginPage() {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState(null);
  const [isSubmitting, setIsSubmitting] = useState(false);

  const { login } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const redirectTo = location.state?.from?.pathname || "/agent";

  const handleSubmit = async (event) => {
    event.preventDefault();
    setError(null);
    setIsSubmitting(true);
    try {
      await login(email.trim(), password);
      navigate(redirectTo, { replace: true });
    } catch (err) {
      const status = err?.response?.status;
      const detail = err?.response?.data?.detail;
      if (!err?.response) {
        setError(
          "Unable to reach the server. Please check your connection or try again later."
        );
      } else if (status === 401) {
        setError("Invalid email or password. Please try again.");
      } else if (status === 403) {
        setError(
          typeof detail === "string"
            ? detail
            : "Your account is inactive. Please contact an administrator."
        );
      } else if (status >= 500) {
        setError("The server encountered an error. Please try again later.");
      } else {
        setError(
          typeof detail === "string"
            ? detail
            : "Sign-in failed. Please try again."
        );
      }
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <div className="login-page">
      <form className="login-page__form" onSubmit={handleSubmit}>
        <h1 className="login-page__title">Sign in</h1>
        <p className="login-page__subtitle">Enterprise Predictive Customer Intelligence Platform</p>

        {error && <div className="login-page__error">{error}</div>}

        <label className="login-page__label" htmlFor="email">
          Email
        </label>
        <input
          id="email"
          type="email"
          className="login-page__input"
          value={email}
          onChange={(e) => setEmail(e.target.value)}
          required
          autoComplete="username"
        />

        <label className="login-page__label" htmlFor="password">
          Password
        </label>
        <input
          id="password"
          type="password"
          className="login-page__input"
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          required
          autoComplete="current-password"
        />

        <button className="login-page__submit-btn" type="submit" disabled={isSubmitting}>
          {isSubmitting ? "Signing in..." : "Sign in"}
        </button>
      </form>
    </div>
  );
}
