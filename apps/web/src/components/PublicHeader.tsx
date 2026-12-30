/**
 * The header every public page wears: the home page's own fixed bar, transparent over
 * the hero and frosted once the page has scrolled past its first screenful. Below
 * 1080px the inline nav folds into a menu button, and the theme toggle is available on
 * the public pages too.
 */

import {
  useEffect,
  useId,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type ReactElement,
} from "react";
import { Link, useLocation } from "react-router-dom";
import { Menu, Moon, Sun, X } from "lucide-react";
import { REPO_URL } from "../content/homepage";
import { GitHubIcon } from "./BrandIcons";
import { useTheme } from "./ThemeToggle";

const NAV_LINKS = [
  { to: "/#features", label: "Features" },
  { to: "/#models", label: "Models" },
  { to: "/#statistics", label: "Statistics" },
  { to: "/#use-cases", label: "Use cases" },
  { to: "/#faq", label: "FAQ" },
] as const;

export function PublicHeader(): ReactElement {
  const [stuck, setStuck] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const toggleRef = useRef<HTMLButtonElement>(null);
  const menuId = useId();
  const location = useLocation();
  const { theme, toggle } = useTheme();

  useEffect(() => {
    const onScroll = (): void => {
      const next = window.scrollY > 12;
      setStuck((current) => (current === next ? current : next));
    };
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  // Following a link (or any navigation) closes the mobile menu.
  useEffect(() => {
    setMenuOpen(false);
  }, [location.key]);

  const onHeaderKeyDown = (event: ReactKeyboardEvent<HTMLElement>): void => {
    if (event.key === "Escape" && menuOpen) {
      event.preventDefault();
      setMenuOpen(false);
      toggleRef.current?.focus();
    }
  };

  return (
    <header
      className={stuck ? "hp-hdr hp-hdr--stuck" : "hp-hdr"}
      onKeyDown={onHeaderKeyDown}
    >
      <div className="hp-wrap hp-hdr__bar">
        <Link to="/" className="hp-hdr__brand">
          <img
            src="/curvestudio-logo.png"
            alt="ConcreteInfo CurveStudio"
            width={165}
            height={44}
          />
        </Link>
        <nav className="hp-hdr__nav" aria-label="Main">
          {NAV_LINKS.map((link) => (
            <Link key={link.to} to={link.to}>
              {link.label}
            </Link>
          ))}
        </nav>
        <a
          className="hp-hdr__gh"
          href={REPO_URL}
          target="_blank"
          rel="noopener noreferrer"
          aria-label="CurveStudio on GitHub"
          title="CurveStudio on GitHub"
        >
          <GitHubIcon />
        </a>
        <button
          type="button"
          className="hp-hdr__theme"
          onClick={toggle}
          aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
          title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
        >
          {theme === "dark" ? (
            <Sun aria-hidden="true" focusable="false" />
          ) : (
            <Moon aria-hidden="true" focusable="false" />
          )}
        </button>
        <button
          ref={toggleRef}
          type="button"
          className="hp-hdr__menu-toggle"
          aria-label={menuOpen ? "Close menu" : "Open menu"}
          aria-expanded={menuOpen}
          aria-controls={menuId}
          onClick={() => setMenuOpen((open) => !open)}
        >
          {menuOpen ? (
            <X aria-hidden="true" focusable="false" />
          ) : (
            <Menu aria-hidden="true" focusable="false" />
          )}
        </button>
        <div className="hp-hdr__cta">
          <Link to="/#login-card" className="btn btn--accent-outline btn--pill">
            Sign in
          </Link>
          <Link to="/register" className="btn btn--primary btn--pill">
            Create account
          </Link>
        </div>
      </div>
      {menuOpen && (
        <nav id={menuId} className="hp-hdr__mobile" aria-label="Main menu">
          {NAV_LINKS.map((link) => (
            <Link key={link.to} to={link.to} onClick={() => setMenuOpen(false)}>
              {link.label}
            </Link>
          ))}
        </nav>
      )}
    </header>
  );
}
