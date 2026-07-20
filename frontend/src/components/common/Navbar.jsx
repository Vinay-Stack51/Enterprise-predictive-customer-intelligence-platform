import { useNavigate } from "react-router-dom";
import { useAuth } from "../../context/AuthContext";

export default function Navbar() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();

  const handleLogout = () => {
    logout();
    navigate("/login");
  };

  return (
    <header className="navbar">
      <div className="navbar__brand">Enterprise CX Intelligence Platform</div>
      <div className="navbar__user">
        {user && (
          <>
            <span className="navbar__user-name">{user.full_name}</span>
            <span className="navbar__user-role">{user.role}</span>
            <button className="navbar__logout-btn" onClick={handleLogout}>
              Log out
            </button>
          </>
        )}
      </div>
    </header>
  );
}
