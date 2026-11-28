export function SiteFooter() {
  return (
    <footer className="mt-16 border-t py-8 text-sm text-muted-foreground">
      <div className="mx-auto max-w-6xl space-y-2 px-4 sm:px-6">
        <p className="font-medium text-foreground/80">
          AI answers can be wrong; always read the passages in context.
        </p>
        <p>
          Scripture:{" "}
          <a href="https://ebible.org/" className="underline underline-offset-2 hover:text-foreground">
            World English Bible
          </a>{" "}
          (public domain, ebible.org). Cross references by{" "}
          <a
            href="https://www.openbible.info/labs/cross-references/"
            className="underline underline-offset-2 hover:text-foreground"
          >
            OpenBible.info
          </a>{" "}
          (CC-BY).
        </p>
      </div>
    </footer>
  );
}
