import assert from 'node:assert/strict'
import { test } from 'node:test'
import { percentile, trimLowDraws } from '../src/lib/draw-trim.ts'

// Ten draws: log_likelihood 1..10, with chain, a param and divergence aligned.
function draws(objectives = ['log_posterior', 'log_likelihood']) {
  const ll = [5, 1, 9, 3, 7, 2, 10, 4, 8, 6]
  return {
    run_id: 'r',
    warmup_cutoff: 0,
    n_draws: 10,
    params: ['beta'],
    objectives,
    chain: ll.map((v) => v % 2),
    draws: {
      beta: ll.map((v) => v * 100),
      log_likelihood: ll,
      log_posterior: ll.map((v) => -v),
    },
    divergent: ll.map((v) => v === 1),
  } as never
}

test('percentile interpolates between order statistics, as numpy does', () => {
  assert.equal(percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 25), 3.25)
  assert.equal(percentile([4, 1, 3, 2], 0), 1)
  assert.equal(percentile([4, 1, 3, 2], 100), 4)
})

test('the lowest draws go, and every row-aligned column goes with them', () => {
  const t = trimLowDraws(draws(), 25)
  assert.equal(t.objective, 'log_likelihood')
  assert.equal(t.cutoff, 3.25)
  assert.equal(t.nHidden, 3)
  const d = t.draws as never as {
    n_draws: number; chain: number[]; divergent: boolean[]
    draws: Record<string, number[]>
  }
  assert.equal(d.n_draws, 7)
  assert.deepEqual(d.draws.log_likelihood, [5, 9, 7, 10, 4, 8, 6])
  assert.deepEqual(d.draws.beta, [500, 900, 700, 1000, 400, 800, 600])
  assert.deepEqual(d.chain, [1, 1, 1, 0, 0, 0, 0])
  assert.equal(d.divergent.length, 7)
  assert.ok(!d.divergent.includes(true), 'the divergent draw had the lowest LL')
})

test('the data-fit likelihood is preferred to the posterior', () => {
  // log_posterior runs opposite to log_likelihood here, so the column used
  // decides which draws go.
  assert.equal(trimLowDraws(draws(), 10).objective, 'log_likelihood')
  assert.equal(trimLowDraws(draws(['log_posterior']), 10).objective, 'log_posterior')
})

test('0% or no likelihood column leaves the draws untouched', () => {
  const d = draws()
  assert.equal(trimLowDraws(d, 0).draws, d)
  const none = trimLowDraws(draws([]), 25)
  assert.equal(none.objective, null)
  assert.equal(none.nHidden, 0)
})
