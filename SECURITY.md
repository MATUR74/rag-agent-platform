# Security Policy

## Reporting a vulnerability

Please report security issues privately to **matur74@inbox.ru**. Do not open a
public GitHub issue for a vulnerability.

Include the affected endpoint or module, reproduction steps, impact and any
suggested fix. I aim to acknowledge reports within a few days.

## Scope

In scope:

- authentication and JWT handling;
- tenant isolation, ACL and RLS;
- document ingestion, parsing and storage;
- PII masking and prompt-injection defences;
- the `/ask` and `/agent` request paths.

Out of scope:

- vulnerabilities in third-party services or models;
- denial of service through unrealistic resource exhaustion;
- issues that require a compromised host or database owner account.

## Secret hygiene

Keys are read from `.env` and are never committed. The repository is checked for
secret patterns before release; if a key is exposed, rotate it first and then
remove it from history.
