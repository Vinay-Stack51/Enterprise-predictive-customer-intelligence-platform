import { NavLink } from "react-router-dom";
import { useAuth } from "../../context/AuthContext";

export default function Sidebar() {
  const { user } = useAuth();
  const isManagerOrAdmin = user?.role === "manager" || user?.role === "admin";

  return (
    <nav className="sidebar">
      <NavLink
        to="/agent"
        className={({ isActive }) => `sidebar__link ${isActive ? "sidebar__link--active" : ""}`}
      >
        Agent Assist
      </NavLink>
      {isManagerOrAdmin && (
        <NavLink
          to="/manager"
          className={({ isActive }) => `sidebar__link ${isActive ? "sidebar__link--active" : ""}`}
        >
          Manager Dashboard
        </NavLink>
      )}
    </nav>
  );
}
