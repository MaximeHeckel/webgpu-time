/** UTC meaning helpers shared by generation and focused semantic checks. */
export const weekdays = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];

export function relativeReference(reference: Date, direction: 'next' | 'last', target: number | 'week' | 'weekend' | 'year'): Date {
  const result = new Date(reference);
  const weekday = reference.getUTCDay();
  let days: number;

  if (target === 'year') {
    result.setUTCFullYear(reference.getUTCFullYear() + (direction === 'next' ? 1 : -1), 0, 1);

    return result;
  }

  if (target === 'week') {
    // Weeks start on Monday; choose Monday of the next or previous calendar week.
    days = -((weekday + 6) % 7) + (direction === 'next' ? 7 : -7);
  } else {
    // Weekend means Saturday. Same-day references move by a full seven days.
    const targetDay = target === 'weekend' ? 6 : target;
    days = direction === 'next'
      ? (targetDay - weekday + 7) % 7 || 7
      : -((weekday - targetDay + 7) % 7 || 7);
  }

  result.setUTCDate(result.getUTCDate() + days);

  return result;
}

// Each quantity phrase receives QUANTITY on every token; UNIT stays separate.
export const fractionalOffsets = [
  { quantity: 'half an', unit: 'hour', amount: 0.5, milliseconds: 3600000 },
  { quantity: 'half a', unit: 'minute', amount: 0.5, milliseconds: 60000 },
  { quantity: 'half a', unit: 'day', amount: 0.5, milliseconds: 86400000 },
  { quantity: 'a quarter of an', unit: 'hour', amount: 0.25, milliseconds: 3600000 },
  { quantity: 'three quarters of an', unit: 'hour', amount: 0.75, milliseconds: 3600000 },
  { quantity: 'one and a half', unit: 'hours', amount: 1.5, milliseconds: 3600000 },
  { quantity: 'two and a half', unit: 'hours', amount: 2.5, milliseconds: 3600000 },
  { quantity: 'an', unit: 'hour', amount: 1, milliseconds: 3600000 },
  { quantity: 'a', unit: 'minute', amount: 1, milliseconds: 60000 },
  { quantity: 'a', unit: 'day', amount: 1, milliseconds: 86400000 },
  { quantity: 'a', unit: 'week', amount: 1, milliseconds: 604800000 },
] as const;

/** Calendar-year offsets preserve month/day/time, clamping leap day if needed. */
export function shiftYears(reference: Date, years: number): Date {
  const result = new Date(reference);
  const month = reference.getUTCMonth();
  const targetYear = reference.getUTCFullYear() + years;
  const lastDay = new Date(Date.UTC(targetYear, month + 1, 0)).getUTCDate();

  result.setUTCFullYear(targetYear, month, Math.min(reference.getUTCDate(), lastDay));

  return result;
}
