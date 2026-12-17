import { Outlet } from 'react-router-dom'

import { Navbar } from '@/components/common/Navbar'

export function AppLayout() {
  return (
    <div className="flex min-h-screen flex-col bg-background text-foreground">
      <Navbar />
      <main className="mx-auto w-full max-w-5xl flex-1 px-4 py-8 sm:px-6">
        <Outlet />
      </main>
      <footer className="border-t bg-card/50">
        <div className="mx-auto flex max-w-5xl items-center justify-between px-4 py-4 text-xs text-muted-foreground sm:px-6">
          <span>Multimodal RAG Based Document Analyser</span>
          <span>Phase 1.2 — Frontend Foundation</span>
        </div>
      </footer>
    </div>
  )
}
