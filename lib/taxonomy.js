// Taksonomi klasifikasi objek untuk membedakan:
// - person/human (manusia)
// - buah (fruit)
// - makhluk hidup lain (hewan/tumbuhan)
// - benda mati / objek non-person (mis. pulpen, ponsel, botol, peralatan)
// Serta status benda hidup vs benda mati.

const PERSON_TERMS = new Set(['person', 'human', 'man', 'woman', 'child', 'boy', 'girl']);

const FRUIT_TERMS = new Set([
  'apple', 'banana', 'orange', 'strawberry', 'pineapple', 'lemon', 'fig',
  'pomegranate', 'custard apple', 'jackfruit', 'granny smith', 'grape',
  'mango', 'watermelon', 'papaya', 'coconut', 'durian', 'avocado', 'lime',
  'pear', 'peach', 'plum', 'cherry', 'kiwi', 'melon',
]);

const LIVING_OTHER_TERMS = new Set([
  'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear',
  'zebra', 'giraffe', 'potted plant', 'plant', 'flower', 'daisy', 'rose',
  'sunflower', 'tree', 'fish', 'goldfish', 'butterfly', 'bee', 'rabbit',
  'hamster', 'turtle', 'frog', 'chicken', 'duck', 'deer', 'monkey',
  'squirrel', 'hen', 'cock', 'leaf',
]);

const NON_LIVING_HINTS = new Set([
  'ballpoint', 'fountain pen', 'quill', 'pencil', 'pen', 'stylus', 'marker',
  'ruler', 'eraser', 'notebook', 'book', 'cell phone', 'smartphone', 'laptop',
  'keyboard', 'mouse', 'monitor', 'bottle', 'cup', 'mug', 'glass', 'bowl',
  'fork', 'knife', 'spoon', 'scissors', 'chair', 'couch', 'bed', 'table',
  'backpack', 'handbag', 'suitcase', 'umbrella', 'watch', 'clock', 'glasses',
  'sunglasses', 'remote', 'tv', 'microwave', 'oven', 'toaster', 'sink',
  'refrigerator', 'bicycle', 'car', 'motorcycle', 'bus', 'truck', 'helmet',
]);

function matchTokenSet(normalizedRaw, tokenSet) {
  if (tokenSet.has(normalizedRaw)) return true;
  const parts = normalizedRaw.split(',').map((p) => p.trim()).filter(Boolean);
  for (const part of parts) {
    if (tokenSet.has(part)) return true;
    for (const term of tokenSet) {
      if (part === term || part.split(/\s+/).includes(term)) {
        return true;
      }
    }
  }
  return false;
}

export function classifyObjectTaxonomy(rawLabel) {
  const cleanLabel = String(rawLabel || '').trim();
  const normalized = cleanLabel.toLowerCase();

  if (!normalized) {
    return {
      label: 'unknown',
      group: 'object_non_living',
      categoryLabel: 'Benda Non-Person',
      isPerson: false,
      isFruit: false,
      isLiving: false,
      livingLabel: 'Benda Mati',
      badgeColor: '#a855f7',
    };
  }

  if (matchTokenSet(normalized, PERSON_TERMS)) {
    return {
      label: cleanLabel,
      group: 'person',
      categoryLabel: 'Manusia (Person)',
      isPerson: true,
      isFruit: false,
      isLiving: true,
      livingLabel: 'Benda Hidup',
      badgeColor: '#22c55e',
    };
  }

  if (matchTokenSet(normalized, FRUIT_TERMS)) {
    return {
      label: cleanLabel,
      group: 'fruit',
      categoryLabel: 'Buah',
      isPerson: false,
      isFruit: true,
      isLiving: true,
      livingLabel: 'Benda Hidup',
      badgeColor: '#f59e0b',
    };
  }

  if (matchTokenSet(normalized, LIVING_OTHER_TERMS)) {
    return {
      label: cleanLabel,
      group: 'living_other',
      categoryLabel: 'Makhluk Hidup Lain',
      isPerson: false,
      isFruit: false,
      isLiving: true,
      livingLabel: 'Benda Hidup',
      badgeColor: '#06b6d4',
    };
  }

  // Pencocokan tambahan berbasis substring aman untuk istilah majemuk ImageNet.
  if (!matchTokenSet(normalized, NON_LIVING_HINTS)) {
    for (const fruit of FRUIT_TERMS) {
      if (normalized.includes(fruit)) {
        return {
          label: cleanLabel,
          group: 'fruit',
          categoryLabel: 'Buah',
          isPerson: false,
          isFruit: true,
          isLiving: true,
          livingLabel: 'Benda Hidup',
          badgeColor: '#f59e0b',
        };
      }
    }
  }

  return {
    label: cleanLabel,
    group: 'object_non_living',
    categoryLabel: 'Benda Non-Person',
    isPerson: false,
    isFruit: false,
    isLiving: false,
    livingLabel: 'Benda Mati',
    badgeColor: '#a855f7',
  };
}

export function summarizeTaxonomyList(labels) {
  const unique = Array.from(new Set((labels || []).map((l) => String(l).trim()).filter(Boolean)));
  const items = unique.map((label) => classifyObjectTaxonomy(label));

  return {
    totalUnique: items.length,
    counts: {
      person: items.filter((i) => i.isPerson).length,
      fruit: items.filter((i) => i.isFruit).length,
      livingOther: items.filter((i) => i.group === 'living_other').length,
      nonPersonObjects: items.filter((i) => !i.isPerson).length,
      living: items.filter((i) => i.isLiving).length,
      nonLiving: items.filter((i) => !i.isLiving).length,
    },
    items,
  };
}
