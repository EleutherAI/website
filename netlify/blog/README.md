# Blog subscriptions and reader counts

The blog publishes all public posts at `/index.xml`. Readers can subscribe directly
in a feed reader, or follow the email button to Feedrabbit and confirm there. Feedrabbit
provides delivery and manages addresses. No mailing list is stored here. Every post
keeps its permalink as the RSS identifier when a typo or tag changes.

## Reading the numbers

The blog deployment stores aggregate daily counts in the site's private Netlify Blobs
store named `blog-metrics`. To get a CSV, use Node 22.12+ with the blog project's
`NETLIFY_SITE_ID` and your own `NETLIFY_AUTH_TOKEN` set in your local environment.
Keep credentials out of Git, web assets and build logs. Run from the repository root.

```sh
npm ci --prefix netlify/blog --omit=dev --ignore-scripts
node netlify/blog/report.mjs 30 > blog-30-days.csv
```

The optional argument is the number of UTC calendar days, including today.
Each row covers one URL. Fields count visible page loads, loads where the reader
reached 75% of the article, clicks on email or RSS links, topic interactions, and
outbound article clicks. Each event counts at most once per page load.
The six source columns group views by broad referrer type. Direct includes unknown
referrers. These are counts of interactions. Repeat visits count again, delivery
and completed signups remain with Feedrabbit, and scrolling cannot prove readership.

The script respects Do Not Track and Global Privacy Control. It sets no cookies and
sends only an allowlisted path, an event name and, for views, a traffic category.
It omits raw referrers, email addresses, query text and user IDs. Netlify handles
HTTP requests and rate limiting under the site's existing hosting settings.
The daily totals stay in the private store until deleted. The endpoint accepts
same-origin writes and has no reporting route. Like any public counter it can miss
events or be inflated by automated traffic. Function invocations and storage count
toward Netlify usage. Only the production hostname sends events.

## Build and verification

The blog Netlify build installs the scoped dependency and generates the path allowlist
from rendered pages before Netlify bundles the function. Preview locally with
`make serve-blog-offline PORT=8061`. Run `make verify` for Hugo checks and
`node --test netlify/blog/record.test.mjs` for counter tests.
