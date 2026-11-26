import { useEffect, useState } from 'react';

// Adapted from the blog's useDebouncedValue hook, with a generic value type.
export default function useDebounce<T>(value: T, delay: number): T {
  const [debouncedValue, setDebouncedValue] = useState(value);

  useEffect(() => {
    const timeout = setTimeout(() => {
      setDebouncedValue(value);
    }, delay);

    // Restart the delay on changes; cancel pending updates on unmount.
    return () => clearTimeout(timeout);
  }, [value, delay]);

  return debouncedValue;
}
