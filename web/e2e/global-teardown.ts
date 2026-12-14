import { assertFormalUnchanged, readFormalSnapshot } from './formal-guard'

export default async function globalTeardown(): Promise<void> {
  assertFormalUnchanged(readFormalSnapshot())
}
