import { AppShell } from "@/components/app-shell";
import { SiteFooter } from "@/components/site-footer";
import { ThemeToggle } from "@/components/theme";

export default function Home() {
  return (
    <>
      <header className="border-b">
        <div className="mx-auto flex max-w-6xl items-start justify-between gap-4 px-4 py-6 sm:px-6">
          <div>
            <h1 className="font-serif text-3xl font-semibold tracking-tight">Wisdom Assistant</h1>
            <p className="mt-1 text-sm tracking-wide text-muted-foreground">
              Job · Psalms · Proverbs · Ecclesiastes · Song of Songs
            </p>
          </div>
          <ThemeToggle />
        </div>
      </header>
      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-8 sm:px-6">
        <AppShell />
      </main>
      <SiteFooter />
    </>
  );
}
