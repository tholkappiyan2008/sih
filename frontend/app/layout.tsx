import type { Metadata } from 'next'
import './globals.css'

export const metadata: Metadata = {
  title: 'Lunar Registration System | Chandrayaan-2',
  description: 'Multi-modal, Sun angle and scale invariant image correspondence using Chandrayaan-2 optical images',
}

export default function RootLayout({
  children,
}: {
  children: React.ReactNode
}) {
  return (
    <html lang="en" className="dark">
      <body className="bg-lunar-950 text-moonlight font-sans min-h-screen">
        <nav className="border-b border-lunar-700 bg-lunar-900/80 backdrop-blur-sm sticky top-0 z-50">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
            <div className="flex items-center justify-between h-14">
              <div className="flex items-center gap-3">
                <div className="w-8 h-8 rounded-full bg-gradient-to-br from-moonlight to-lunar-400 flex items-center justify-center">
                  <span className="text-lunar-900 text-xs font-bold">🌙</span>
                </div>
                <span className="text-moonlight font-semibold text-sm tracking-wide">
                  LUNAR REGISTRATION
                </span>
                <span className="text-lunar-400 text-xs">v1.0</span>
              </div>
              <div className="flex items-center gap-6">
                <a href="/" className="text-sm text-moonlight-cool hover:text-moonlight transition-colors">
                  Dashboard
                </a>
                <a href="/register" className="text-sm text-moonlight-cool hover:text-moonlight transition-colors">
                  New Registration
                </a>
                <a href="/benchmark" className="text-sm text-moonlight-cool hover:text-moonlight transition-colors">
                  Benchmark
                </a>
                <a href="/results" className="text-sm text-moonlight-cool hover:text-moonlight transition-colors">
                  Results
                </a>
              </div>
            </div>
          </div>
        </nav>
        <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
          {children}
        </main>
      </body>
    </html>
  )
}
