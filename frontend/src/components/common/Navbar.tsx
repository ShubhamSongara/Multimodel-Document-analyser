import { useId, useState } from 'react'
import { FileSearch, LogOut, Menu, X } from 'lucide-react'
import { Link, NavLink, useNavigate } from 'react-router-dom'

import { Button } from '@/components/ui/button'
import { useAuth } from '@/context/AuthContext'
import { cn } from '@/utils/cn'

export function Navbar() {
  const [mobileOpen, setMobileOpen] = useState(false)
  const [isLoggingOut, setIsLoggingOut] = useState(false)
  const menuId = useId()
  const navigate = useNavigate()
  const { isAuthenticated, logout } = useAuth()

  const appName = import.meta.env.VITE_APP_NAME?.trim() || 'Multimodal RAG Document Analyser'

  const navItems = isAuthenticated
    ? [
        { to: '/dashboard', label: 'Dashboard' },
        { to: '/documents', label: 'Documents' },
        { to: '/status', label: 'System Status' },
      ]
    : [
        { to: '/login', label: 'Sign in' },
        { to: '/register', label: 'Register' },
        { to: '/status', label: 'System Status' },
      ]

  async function handleLogout() {
    if (isLoggingOut) return
    setIsLoggingOut(true)
    try {
      await logout()
    } catch {
      // AuthContext clears local state even on backend error.
    } finally {
      setIsLoggingOut(false)
      setMobileOpen(false)
      navigate('/login', { replace: true })
    }
  }

  return (
    <header className="sticky top-0 z-40 border-b bg-card/95 backdrop-blur-sm">
      <div className="mx-auto flex h-16 max-w-5xl items-center justify-between px-4 sm:px-6">
        <Link
          to={isAuthenticated ? '/dashboard' : '/login'}
          className="flex items-center gap-2.5 text-sm font-semibold tracking-tight text-foreground sm:text-base"
          onClick={() => setMobileOpen(false)}
        >
          <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-primary text-primary-foreground">
            <FileSearch className="h-4 w-4" aria-hidden="true" />
          </span>
          <span className="truncate">{appName}</span>
        </Link>

        <nav aria-label="Primary" className="relative flex items-center">
          <Button
            variant="ghost"
            size="icon"
            className="sm:hidden"
            aria-expanded={mobileOpen}
            aria-controls={menuId}
            aria-label={mobileOpen ? 'Close navigation menu' : 'Open navigation menu'}
            onClick={() => setMobileOpen((prev) => !prev)}
          >
            {mobileOpen ? (
              <X className="h-5 w-5" aria-hidden="true" />
            ) : (
              <Menu className="h-5 w-5" aria-hidden="true" />
            )}
          </Button>

          <ul
            id={menuId}
            className={cn(
              'sm:flex sm:items-center sm:gap-1',
              mobileOpen
                ? 'absolute right-0 top-12 flex w-52 flex-col gap-1 rounded-lg border bg-card p-2 shadow-md sm:static sm:w-auto sm:flex-row sm:border-0 sm:bg-transparent sm:p-0 sm:shadow-none'
                : 'hidden sm:flex',
            )}
          >
            {navItems.map((item) => (
              <li key={item.to}>
                <NavLink
                  to={item.to}
                  onClick={() => setMobileOpen(false)}
                  className={({ isActive }) =>
                    cn(
                      'block rounded-md px-3 py-2 text-sm font-medium transition-colors',
                      isActive
                        ? 'bg-secondary text-foreground'
                        : 'text-muted-foreground hover:bg-accent hover:text-foreground',
                    )
                  }
                >
                  {item.label}
                </NavLink>
              </li>
            ))}

            {isAuthenticated ? (
              <li>
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={handleLogout}
                  disabled={isLoggingOut}
                  className="w-full justify-start sm:w-auto"
                >
                  <LogOut className="h-4 w-4" aria-hidden="true" />
                  <span>{isLoggingOut ? 'Signing out...' : 'Logout'}</span>
                </Button>
              </li>
            ) : null}
          </ul>
        </nav>
      </div>
    </header>
  )
}
