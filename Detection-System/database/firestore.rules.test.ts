/**
 * Phase 0 TDD Specification for PhytoScan Firestore Security Rules.
 * Verifies that all 12 Dirty Dozen attack vectors are explicitly blocked
 * by the Eight Pillars implemented in firestore.rules.
 */

export interface DirtyDozenScenario {
  id: number;
  name: string;
  path: string;
  operation: 'get' | 'list' | 'create' | 'update' | 'delete';
  expected: 'PERMISSION_DENIED';
  payload?: Record<string, unknown>;
}

export const DIRTY_DOZEN_SCENARIOS: DirtyDozenScenario[] = [
  {
    id: 1,
    name: 'Unauthenticated read blocked',
    path: '/users/userA/diagnoses/diag1',
    operation: 'get',
    expected: 'PERMISSION_DENIED',
  },
  {
    id: 2,
    name: 'Unverified email blocked on profile create',
    path: '/users/userA',
    operation: 'create',
    expected: 'PERMISSION_DENIED',
    payload: { uid: 'userA', displayName: 'Test' },
  },
  {
    id: 3,
    name: 'Cross-user diagnosis list blocked',
    path: '/users/userA/diagnoses',
    operation: 'list',
    expected: 'PERMISSION_DENIED',
  },
  {
    id: 4,
    name: 'Identity spoofing in diagnosis userId blocked',
    path: '/users/userA/diagnoses/diag1',
    operation: 'create',
    expected: 'PERMISSION_DENIED',
    payload: { id: 'diag1', userId: 'victimUserB' },
  },
  {
    id: 5,
    name: 'Orphaned diagnosis without parent user profile blocked',
    path: '/users/newUserWithoutProfile/diagnoses/diag1',
    operation: 'create',
    expected: 'PERMISSION_DENIED',
  },
  {
    id: 6,
    name: 'Shadow ghost field injection blocked',
    path: '/users/userA/diagnoses/diag1',
    operation: 'create',
    expected: 'PERMISSION_DENIED',
    payload: { isVerifiedAdmin: true },
  },
  {
    id: 7,
    name: 'Malformed or oversized path ID rejected',
    path: '/users/userA/diagnoses/invalid$id..slash',
    operation: 'create',
    expected: 'PERMISSION_DENIED',
  },
  {
    id: 8,
    name: 'Client-forged createdAt timestamp rejected',
    path: '/users/userA/diagnoses/diag1',
    operation: 'create',
    expected: 'PERMISSION_DENIED',
    payload: { createdAt: '2020-01-01T00:00:00Z' },
  },
  {
    id: 9,
    name: 'Mutation of immutable predictedClass on update blocked',
    path: '/users/userA/diagnoses/diag1',
    operation: 'update',
    expected: 'PERMISSION_DENIED',
    payload: { predictedClass: 'Apple___healthy' },
  },
  {
    id: 10,
    name: 'Oversized thumbnail payload (>140KB) blocked',
    path: '/users/userA/diagnoses/diag1',
    operation: 'update',
    expected: 'PERMISSION_DENIED',
    payload: { thumbnailDataUrl: 'data:image/jpeg;base64,' + 'A'.repeat(200000) },
  },
  {
    id: 11,
    name: 'Oversized topPredictions array (>38 items) blocked',
    path: '/users/userA/diagnoses/diag1',
    operation: 'create',
    expected: 'PERMISSION_DENIED',
    payload: { topPredictions: Array.from({ length: 50 }, () => ({ classId: 'x', probability: 0.02 })) },
  },
  {
    id: 12,
    name: 'Root /users collection enumeration blocked',
    path: '/users',
    operation: 'list',
    expected: 'PERMISSION_DENIED',
  },
];
