# Desktop Store release requirements

Checked against official Apple and Microsoft pages on 2026-10-21. Policies and
SDK deadlines change; check them again before submission. This is engineering
guidance, not legal advice or a promise of approval.

## What reviewers check

Both Stores review more than feature count: installation and launch, stability,
claimed functionality, security, privacy, honest descriptions and screenshots,
appropriate permissions, content and age rating, intellectual property rights,
and applicable payment rules. Provide small redistributable sample data and
clear review steps so a reviewer can test import, Auto Detect, editing, lineage,
CSV export and reopening without the developer's disks or repositories.

Apple Mac App Store rules 2.4.5 require proper sandboxing and a self contained
single app installation bundle, packaged and submitted with Xcode technologies.
An app bundle may contain Python, shared libraries and helpers; it does not have
to be one executable. Runtime dependency installers, mutable shared code and
arbitrary downloaded executable features must not be used by a Store release.
The app and nested Python, QtWebEngine, backend and FFmpeg helpers need suitable
distribution signatures and sandbox validation. User selected external TIFF
folders and every synchronized CSV root need persistent security scoped access;
saved path strings and an entitlement template do not implement that access.

Current local Mac builds use ad hoc signatures, not a developer team identity;
they are NOT Mac App Store ready. Do not merely turn on sandbox entitlements on
the working app: validate file access and all child processes first. A Developer
ID notarized direct download is a different distribution route, not App Store
approval. Review third party license rights, especially the chosen Qt licensing
route and model/data redistribution. Required privacy policies, Store privacy
answers and any required API/SDK privacy manifests must reflect actual behavior.

For Microsoft Store, prefer the existing MSIX route for the desktop application.
Use the actual Partner Center identity, publisher and declared full trust
capability, with native Windows builds and WACK validation. Microsoft signs the
MSIX/AppX Store delivery; that does not validate our application or exempt it
from policy. EXE/MSI installers are also accepted, but official package
requirements call for signed installer/PE payloads, a versioned immutable HTTPS
URL, silent offline installation and no unrelated bundled software. A loose
portable EXE is not automatically a compliant installer. Test standard-user
installation, upgrade, uninstall, offline use and real data on Windows 10/11.

The shared Python sources can support both platforms. Platform native algorithm
binaries, signed packaging and real operating-system acceptance remain separate.
No Windows pass is inferred from a successful Mac build.

## Timing, not a service guarantee

Apple's current App Review page says typically at least 50% of submissions are
reviewed within 24 hours and 90% within 48 hours. Microsoft's current MSIX and
EXE/MSI certification pages say up to three business days, with the listing
typically visible about 15 minutes after approval. Rejections, missing review
materials, account enrollment and resubmission add time; these figures do not
include engineering work to make this app ready.

Microsoft's policy page currently publishes version 7.20, effective 2026-10-22
(the day after this audit). Check the effective version and change history when
planning a future submission rather than calling a forthcoming policy already
in force.

## Evidence gates

Codec compatibility and native codecs must pass actual decode tests in the
finished app, not only Python imports. Run `scripts/package_studio.py` with
`--dataset-cases` and compare decoded pixels, labels, centers and GEFF nodes
against a verified baseline. Codec tests cannot promise support for every
possible future compression format or replace clean-machine/GPU tests.

`scripts/check_store_readiness.py` provides a read-only preflight for either
platform. It reports missing technical evidence and manual release requirements;
it intentionally cannot certify Store approval. It does not sign, submit,
enable sandboxing, change business terms, or claim licenses were approved.

## Official sources

- Apple review rules (2.1, 2.4.5, 2.5, 5.1, 5.2): https://developer.apple.com/app-store/review/guidelines/
- Apple review process and timing: https://developer.apple.com/distribute/app-review/
- Apple Sandbox: https://developer.apple.com/documentation/security/app-sandbox
- Microsoft policies and effective version: https://learn.microsoft.com/en-us/windows/apps/publish/store-policies
- Microsoft MSIX certification: https://learn.microsoft.com/en-us/windows/apps/publish/publish-your-app/msix/app-certification-process
- Microsoft EXE/MSI certification: https://learn.microsoft.com/en-us/windows/apps/publish/publish-your-app/msi/app-certification-process
- Microsoft installer requirements: https://learn.microsoft.com/en-us/windows/apps/publish/publish-your-app/msi/app-package-requirements
