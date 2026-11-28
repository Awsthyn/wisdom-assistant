import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { QUOTA_MESSAGE, QuotaBanner, StreamErrorNotice } from "@/components/status-banners";

describe("QuotaBanner", () => {
  // Protects the early warning from /health; rejects hiding an exhausted quota.
  it("shows the quota message when the quota is exhausted", () => {
    render(<QuotaBanner exhausted resetsAt={null} />);

    expect(screen.getByRole("alert")).toHaveTextContent("Daily AI quota used up");
    expect(screen.getByRole("alert")).toHaveTextContent(QUOTA_MESSAGE);
  });

  // Protects a clean page; rejects a quota banner while the quota is available.
  it("renders nothing while the quota is available", () => {
    const { container } = render(<QuotaBanner exhausted={false} />);

    expect(container).toBeEmptyDOMElement();
  });
});

describe("StreamErrorNotice", () => {
  // Protects the 429 path; rejects a rate-limit notice without the waiting time.
  it("tells a rate-limited visitor how long to wait", () => {
    render(
      <StreamErrorNotice
        error={{ code: "rate_limited", message: "Rate limit reached.", retryAfterSeconds: 1500 }}
      />,
    );

    expect(screen.getByRole("alert")).toHaveTextContent("You can ask again in 25 minutes.");
  });
});
