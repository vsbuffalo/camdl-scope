import assert from 'node:assert/strict'
import { test } from 'node:test'
import { lowestK, matchingK, rankChains } from '../src/lib/chain-rank.ts'

const series = (chain: number, values: number[]) => ({
  chain,
  iters: values.map((_, i) => i),
  values,
})

test('chains rank by the median of the final quarter of the objective', () => {
  const r = rankChains([
    {
      param: 'log_posterior',
      series: [
        // Starts low and climbs: ranked by where it ended (-10), not its start.
        series(0, [-900, -900, -900, -10, -10, -10, -10, -10]),
        // Stuck far below the others.
        series(1, [-500, -500, -500, -500, -500, -500, -500, -500]),
        series(2, [-20, -20, -20, -20, -20, -20, -20, -20]),
      ],
    },
  ])!
  assert.equal(r.objective, 'log_posterior')
  assert.deepEqual(r.lowestFirst, [1, 2, 0])
})

test('one excursion in the tail does not move a chain', () => {
  const r = rankChains([
    {
      param: 'log_posterior',
      series: [
        series(0, [...Array(15).fill(-10), -9999]),
        series(1, Array(16).fill(-50)),
      ],
    },
  ])!
  assert.deepEqual(r.lowestFirst, [1, 0])
})

test('log-posterior is preferred; a sparser preferred column yields to a denser one', () => {
  const both = rankChains([
    { param: 'log_likelihood', series: [series(0, [-1]), series(1, [-2])] },
    { param: 'log_posterior', series: [series(0, [-2]), series(1, [-1])] },
  ])!
  assert.equal(both.objective, 'log_posterior')

  const if2 = rankChains([
    { param: 'loglik', series: [series(0, [-5])] },
    { param: 'if2_perturbed_loglik', series: [series(0, [-5]), series(1, [-9])] },
  ])!
  assert.equal(if2.objective, 'if2_perturbed_loglik')
  assert.deepEqual(if2.lowestFirst, [1, 0])
})

test('no objective trace gives no ranking', () => {
  assert.equal(rankChains([{ param: 'beta', series: [series(0, [1])] }]), null)
})

test('dropping the lowest k always leaves one chain, and is recognised back', () => {
  const r = rankChains([
    {
      param: 'log_posterior',
      series: [series(0, [-1]), series(1, [-3]), series(2, [-2])],
    },
  ])!
  assert.deepEqual([...lowestK(r, 2)], [1, 2])
  assert.equal(lowestK(r, 9).size, 2)
  assert.equal(matchingK(r, new Set([1, 2])), 2)
  assert.equal(matchingK(r, new Set()), 0)
  assert.equal(matchingK(r, new Set([0])), null)
})
