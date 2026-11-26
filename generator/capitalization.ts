/** Vary whole-word case without changing numbers, ordinal suffixes, or labels. */
export function varyCapitalization(texts: readonly string[], random: () => number): string[] {
  // Keep natural spelling too; sample the same styles for every semantic role.
  const style = Math.floor(random() * 6);
  let firstWord = true;

  return texts.map(text => text.replace(/\d+(?:st|nd|rd|th)\b|[A-Za-z]+/g, word => {
    // Encoder v1 treats lowercase ordinals such as 15th as a single token.
    if (/^\d/.test(word)) return word;

    const lower = word.toLowerCase();
    const title = lower[0]!.toUpperCase() + lower.slice(1);
    const isFirst = firstWord;
    firstWord = false;

    switch (style) {
      case 0: return word;
      case 1: return lower;
      case 2: return word.toUpperCase();
      case 3: return title;
      case 4: return isFirst ? title : lower;
      default: {
        // Independent word casing also covers inputs like "tomorrow at 3PM".
        const choices = [lower, title, word.toUpperCase()];

        return choices[Math.floor(random() * choices.length)]!;
      }
    }
  }));
}
