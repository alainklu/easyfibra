# AGENTS.md

## Project overview

EasyFibra is a single-file, client-side web app (`index.html`) for managing IP
address allocations (supernets and CIDR block assignments). All markup, CSS, and
JavaScript live inline in `index.html`. State is persisted in the browser via
`localStorage`; an optional "Cloud Sync" tab talks to a Google Apps Script
endpoint (requires outbound internet to Google and is not needed for core use).

The UI is in Italian. Default login credentials are hardcoded in the app:
username `easyfibra`, password `easy4444`.

## Cursor Cloud specific instructions

- There is no package manager, build step, test suite, or linter. The "app" is a
  single static file, so development just means serving `index.html`.
- Run the dev server from the repo root with `python3 -m http.server 8000`, then
  open `http://localhost:8000/index.html`. Any static file server works.
- Core features (login, add supernet, assign CIDR blocks) run fully client-side
  using `localStorage`; no network/backend is required to develop or test them.
- The "Cloud Sync" tab posts to a hardcoded Google Apps Script URL and needs
  outbound internet to Google; it is optional and unrelated to core functionality.
