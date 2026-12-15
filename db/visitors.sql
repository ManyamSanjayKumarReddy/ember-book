-- Unique visitors to the site, for the count on the landing page. One row per browser: an anonymous random id kept in
-- a first-party cookie. Nothing else about the visitor is stored.
CREATE TABLE IF NOT EXISTS site_visitor (
  id         uuid        PRIMARY KEY,
  first_seen timestamptz NOT NULL DEFAULT now()
);
