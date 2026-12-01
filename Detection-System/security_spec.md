# PhytoScan Firestore Security Specification (Phase 0 & Red Team Audit)

## 1. Data Invariants
1. **Owner-Only Profile Root (`/users/{userId}`)**:
   - Only an authenticated, email-verified user whose `request.auth.uid == userId` may read (`get`), create, or update their own profile document.
   - Top-level `list` on `/users` is strictly forbidden to prevent user enumeration.
   - Profile documents hold zero sensitive PII (only `uid`, `displayName`, `createdAt`, `updatedAt`).
2. **Master Gate for Diagnoses (`/users/{userId}/diagnoses/{diagnosisId}`)**:
   - A `DiagnosisEntry` cannot exist without an existing parent `/users/{userId}` document (`exists()` check after auth + static validation).
   - `userId` in the document must match both `{userId}` path parameter and `request.auth.uid`, and is immutable after creation.
   - `id` in the document must match `{diagnosisId}` path parameter (`^[a-zA-Z0-9_\-]+$`, max 128 chars).
   - `createdAt` must equal `request.time` on creation and remain immutable on update; `updatedAt` must equal `request.time` on both create and update.
3. **Strict Volumetric & Schema Bounds**:
   - All strings enforce explicit `.size()` ceilings synchronized with `firebase-blueprint.json`.
   - Arrays (`gradCamGrid`, `topPredictions`, `visualObservations`) enforce strict `.size()` bounds and element checks.
   - `confidence` must be in `[0, 1]` and `leafCoverageEstimate` in `[0, 100]`.
4. **Secure List Queries**:
   - `allow list` on `/users/{userId}/diagnoses` explicitly enforces `resource.data.userId == request.auth.uid` without `get()`/`exists()` lookups.

## 2. The "Dirty Dozen" Attack Payloads (Expected: PERMISSION_DENIED)
1. **Unauthenticated Read/Write**: Read or write `/users/u1/diagnoses/d1` with `auth == null`.
2. **Unverified Email Write**: Google/auth token with `email_verified: false` attempting `create` on `/users/u1`.
3. **Cross-User Read (`get` / `list`)**: Verified user `u2` attempting `get` or `list` on `/users/u1/diagnoses`.
4. **Identity Spoofing on Create**: Verified user `u1` attempting `create` on `/users/u1/diagnoses/d1` with `data.userId = "u2"`.
5. **Orphaned Subcollection Write**: Verified user `u1` creating `/users/u1/diagnoses/d1` when parent `/users/u1` does not exist.
6. **Shadow / Ghost Field Injection**: Creating or updating a diagnosis with an undeclared field `{ isVerifiedAdmin: true }`.
7. **Path ID Poisoning**: Creating a document with `{diagnosisId}` > 128 chars or containing invalid characters (`../etc`).
8. **Timestamp Forgery**: Sending `createdAt: Timestamp(2020-01-01)` instead of `request.time`.
9. **Immutable Field Mutation**: Updating `predictedClass`, `userId`, `id`, or `createdAt` on an existing diagnosis.
10. **Denial-of-Wallet Oversized String**: Injecting a 500 KB `specimenLabel` or `thumbnailDataUrl` (>140,000 chars).
11. **Array Flood / Type Poisoning**: Injecting 500 elements into `topPredictions` (max 38) or non-numeric strings into `gradCamGrid`.
12. **Global Enumeration**: Authenticated user attempting `list` on `/users` or arbitrary root paths `/diagnoses`.

## 3. Red Team Audit Matrix
| Collection | Identity Spoofing | State / Field Mutation | Resource Poisoning | Shadow Update | Query Trust |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `/users/{userId}` | Blocked (`uid == userId == request.auth.uid`) | Blocked (`uid` & `createdAt` immutable) | Blocked (`displayName.size() <= 120`, `isValidId`) | Blocked (`hasOnly` + `affectedKeys().hasOnly`) | Blocked (`allow list: if false`) |
| `/users/{userId}/diagnoses/{diagnosisId}` | Blocked (`userId == userId == request.auth.uid`) | Blocked (only `thumbnailDataUrl`, `gradCamDataUrl`, `updatedAt` updatable via `affectedKeys`) | Blocked (all string `.size()` & array `.size()` checked) | Blocked (`hasAll` + `hasOnly` + `isValidDiagnosisEntry`) | Blocked (`resource.data.userId == request.auth.uid`) |
