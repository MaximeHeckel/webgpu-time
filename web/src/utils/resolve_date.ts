type TokenPrediction = { token: string; label: string; score: number };

/** Resolve our supported date expressions using local time and explicit defaults. */
export function resolveDate(predictions: TokenPrediction[], reference = new Date()): string {
  const parts = (label: string) => predictions.filter(item => item.label === label)
    .map(item => item.token.toLowerCase());
  const single = (label: string) => {
    const values = parts(label);

    if (values.length > 1) throw new Error('Please enter one date and time.');

    return values[0];
  };
  const number = (value: string) => {
    const words = ['zero', 'one', 'two', 'three', 'four', 'five', 'six',
      'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve'];
    const parsed = /^\d+(st|nd|rd|th)?$/.test(value)
      ? Number(value.replace(/(st|nd|rd|th)$/, '')) : words.indexOf(value);

    if (!Number.isSafeInteger(parsed) || parsed < 0) throw new Error(`Unrecognized number: ${value}`);

    return parsed;
  };

  const month = single('MONTH');
  const day = single('DAY_OF_MONTH');
  const year = single('YEAR');
  const relative = parts('RELATIVE_DAY').join(' ');
  const bareWeekday = /^(sunday|monday|tuesday|wednesday|thursday|friday|saturday)$/.test(relative);
  // Fractions such as 'a quarter of an' occupy several QUANTITY tokens.
  const quantity = parts('QUANTITY').join(' ') || undefined;
  const unit = single('UNIT');
  const direction = parts('OFFSET_DIRECTION').join(' ');
  const hour = single('HOUR');
  const minute = single('MINUTE');
  const meridiem = single('MERIDIEM');
  const alias = single('TIME_ALIAS');
  const hasClock = hour !== undefined || alias !== undefined;
  const hasCalendar = month !== undefined || day !== undefined || year !== undefined;
  const hasOffset = quantity !== undefined || unit !== undefined || direction !== '';

  if (Number(hasCalendar) + Number(Boolean(relative)) + Number(hasOffset) > 1) {
    throw new Error('Please enter one date expression.');
  }

  const date = new Date(reference);

  if (hasOffset) {
    // Offsets measure elapsed time from now, preserving the reference clock.
    const milliseconds: Record<string, number> = {
      second: 1000, sec: 1000, minute: 60000, hour: 3600000, day: 86400000, week: 604800000,
    };
    const multiplier = unit ? milliseconds[unit === 's' ? 'second' : unit.replace(/s$/, '')] : undefined;

    const calendarUnit = unit === 'year' || unit === 'years' || unit === 'decade' || unit === 'decades';

    if (quantity === undefined || (!multiplier && !calendarUnit) || !['in', 'from now', 'ago'].includes(direction)
        || hasClock || minute !== undefined || meridiem !== undefined) {
      throw new Error('Use an offset such as “in two hours”.');
    }

    const fractions: Record<string, number> = {
      a: 1, an: 1,
      'half a': 0.5, 'half an': 0.5,
      'a quarter of an': 0.25, 'three quarters of an': 0.75,
      'one and a half': 1.5, 'two and a half': 2.5,
    };
    const amount = Object.hasOwn(fractions, quantity) ? fractions[quantity] : number(quantity);

    const sign = direction === 'ago' ? -1 : 1;

    if (calendarUnit) {
      if (!Number.isSafeInteger(amount)) throw new Error('Please use whole years or decades.');

      const years = amount * (unit!.startsWith('decade') ? 10 : 1) * sign;
      const targetYear = reference.getFullYear() + years;
      const month = reference.getMonth();

      if (targetYear < 1000 || targetYear > 9999) throw new Error('The resulting year is out of range.');

      const lastDay = new Date(targetYear, month + 1, 0).getDate();

      date.setFullYear(targetYear, month, Math.min(reference.getDate(), lastDay));
    } else {
      date.setTime(reference.getTime() + amount * multiplier! * sign);
    }
  } else {
    // Start with today/current year and noon; advance implicit dates below if needed.
    date.setHours(12, 0, 0, 0);

    if (hasCalendar) {
      const months = ['january', 'february', 'march', 'april', 'may', 'june',
        'july', 'august', 'september', 'october', 'november', 'december'];
      const monthIndex = month === undefined ? date.getMonth()
        : months.findIndex(name => month === name || month === name.slice(0, 3));
      const dayNumber = day === undefined ? 1 : number(day);
      let yearNumber = year === undefined ? reference.getFullYear() : number(year);

      if (monthIndex < 0 || dayNumber < 1 || dayNumber > 31 || yearNumber < 1000 || yearNumber > 9999) {
        throw new Error('Please enter a valid calendar date.');
      }

      // February 29 without a year means the next leap-year occurrence.
      if (year === undefined && monthIndex === 1 && dayNumber === 29) {
        while (new Date(yearNumber, 1, 29).getMonth() !== 1) yearNumber++;
      }

      date.setFullYear(yearNumber, monthIndex, dayNumber);

      // Reject rollover such as February 30 becoming a date in March.
      if (date.getMonth() !== monthIndex || date.getDate() !== dayNumber) {
        throw new Error('That day does not exist in the selected month.');
      }
    } else if (relative) {
      const offsets: Record<string, number> = {
        yesterday: -1, today: 0, tomorrow: 1, 'the day after tomorrow': 2,
      };

      let days: number;

      if (Object.hasOwn(offsets, relative)) {
        days = offsets[relative];
      } else {
        const match = /^(?:(next|last) )?(sunday|monday|tuesday|wednesday|thursday|friday|saturday|week|weekend|year)$/.exec(relative);

        if (!match || (!match[1] && !bareWeekday)) throw new Error('This relative date is not supported yet. Please choose one day.');

        const [, direction, target] = match;
        const weekday = reference.getDay();

        if (target === 'year') {
          date.setFullYear(reference.getFullYear() + (direction === 'next' ? 1 : -1), 0, 1);
          days = 0;
        } else if (target === 'week') {
          // Monday of the next/previous calendar week, matching our examples.
          days = -((weekday + 6) % 7) + (direction === 'next' ? 7 : -7);
        } else {
          const weekdays = ['sunday', 'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday'];
          const targetDay = target === 'weekend' ? 6 : weekdays.indexOf(target);

          // Bare weekdays can mean today; explicit next/last always move a full week on the same weekday.
          days = bareWeekday ? (targetDay - weekday + 7) % 7 : direction === 'next'
            ? (targetDay - weekday + 7) % 7 || 7
            : -((weekday - targetDay + 7) % 7 || 7);
        }
      }

      // Calendar-day arithmetic keeps the requested local clock across DST.
      date.setDate(date.getDate() + days);
    } else if (!hasClock) {
      throw new Error('Could not recognize a supported date or time.');
    }

    if (alias !== undefined) {
      if (!['noon', 'midnight'].includes(alias) || hour !== undefined || minute !== undefined || meridiem !== undefined) {
        throw new Error('Please enter one clock time.');
      }

      date.setHours(alias === 'noon' ? 12 : 0, 0, 0, 0);
    } else if (hour !== undefined) {
      let hours = number(hour);
      const minutes = minute === undefined ? 0 : number(minute);

      if (minutes > 59 || (meridiem !== undefined
        ? !['am', 'pm'].includes(meridiem) || hours < 1 || hours > 12 : hours > 23)) {
        throw new Error('Please enter a valid clock time.');
      }

      // Without AM/PM, interpret the hour as a 24-hour clock value.
      if (meridiem !== undefined) hours = hours % 12 + (meridiem === 'pm' ? 12 : 0);

      date.setHours(hours, minutes, 0, 0);

      if (date.getHours() !== hours || date.getMinutes() !== minutes) {
        throw new Error('That local time does not exist because of a daylight-saving change.');
      }
    } else if (minute !== undefined || meridiem !== undefined) {
      throw new Error('Please include an hour with that clock time.');
    }

    // Implicit dates, including bare weekdays, move forward. Explicit years and days such
    // as "today" or "yesterday" keep their stated meaning, even in the past.
    if ((!relative || bareWeekday) && date.getTime() <= reference.getTime()) {
      const hours = date.getHours();
      const minutes = date.getMinutes();

      if (bareWeekday) {
        date.setDate(date.getDate() + 7);
      } else if (!hasCalendar && hasClock) {
        date.setDate(date.getDate() + 1);
      } else if (hasCalendar && year === undefined) {
        const targetMonth = date.getMonth();
        const targetDay = date.getDate();
        let nextYear = date.getFullYear() + 1;

        // Skip non-leap years rather than silently rolling February 29 to March.
        while (new Date(nextYear, targetMonth, targetDay).getMonth() !== targetMonth) nextYear++;

        date.setFullYear(nextYear, targetMonth, targetDay);
      }

      if (date.getHours() !== hours || date.getMinutes() !== minutes) {
        throw new Error('That local time does not exist because of a daylight-saving change.');
      }
    }
  }

  // Locale controls date wording; the browser's timezone determines the clock
  // and timezone suffix. Always show the full year and hours/minutes/seconds.
  return new Intl.DateTimeFormat(undefined, {
    year: 'numeric', month: 'long', day: 'numeric',
    hour: '2-digit', minute: '2-digit', second: '2-digit',
    hourCycle: 'h23', timeZoneName: 'short',
  }).format(date);
}
