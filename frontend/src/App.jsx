import { Navigate, Route, BrowserRouter as Router, Routes } from "react-router-dom";
import Navbar from "./components/common/Navbar";
import ProtectedRoute from "./components/common/ProtectedRoute";
import Sidebar from "./components/common/Sidebar";
import { AuthProvider, useAuth } from "./context/AuthContext";
import AgentDashboardPage from "./pages/AgentDashboardPage";
import CallDetailPage from "./pages/CallDetailPage";
import LoginPage from "./pages/LoginPage";
import ManagerDashboardPage from "./pages/ManagerDashboardPage";

function AppShell({ children }) {
  const { isAuthenticated } = useAuth();

  if (!isAuthenticated) {
    return <div className="app-shell app-shell--unauthenticated">{children}</div>;
  }

  return (
    <div className="app-shell">
      <Navbar />
      <div className="app-shell__body">
        <Sidebar />
        <main className="app-shell__content">{children}</main>
      </div>
    </div>
  );
}

function AppRoutes() {
  return (
    <AppShell>
      <Routes>
        <Route path="/login" element={<LoginPage />} />
        <Route
          path="/agent"
          element={
            <ProtectedRoute>
              <AgentDashboardPage />
            </ProtectedRoute>
          }
        />
        <Route
          path="/agent/calls/:callId"
          element={
            <ProtectedRoute>
              <CallDetailPage />
            </ProtectedRoute>
          }
        />
        <Route
          path="/manager"
          element={
            <ProtectedRoute allowedRoles={["admin", "manager"]}>
              <ManagerDashboardPage />
            </ProtectedRoute>
          }
        />
        <Route path="/" element={<Navigate to="/agent" replace />} />
        <Route path="*" element={<Navigate to="/agent" replace />} />
      </Routes>
    </AppShell>
  );
}

export default function App() {
  return (
    <Router>
      <AuthProvider>
        <AppRoutes />
      </AuthProvider>
    </Router>
  );
}
