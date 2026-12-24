//! The attributes that a Bluetooth Low Energy device offers to a phone, in an array: no heap, and
//! pointers of two bytes.
//!
//! The device declares its services, each with its characteristics. The phone reads and writes an
//! attribute by its handle, which is its number, and subscribes to a value to be notified of its
//! changes. The two are bonded, so a subscription outlives a restart, as the values do: the device
//! saves the table to its flash as the bytes that it is, and checks them when it loads them.
//!
//! An edit leaves the old bytes behind, and an array does not grow. So [`set_value`] copies the
//! table without them where a value would not fit.

use std::{iter, mem::MaybeUninit};

use nearest::{Edit, Near, Region, Word, flat};

#[flat]
#[derive(Debug, PartialEq)]
struct Table {
  services: Near<[Service], i16>,
}

#[flat]
#[derive(Debug, PartialEq)]
struct Service {
  uuid: Uuid,
  characteristics: Near<[Characteristic], i16>,
}

#[flat]
#[derive(Debug, PartialEq)]
struct Characteristic {
  uuid: Uuid,
  writable: bool,
  notify: Notify,
  value: Near<[u8], i16>,
}

/// Whether the device notifies the phone of each change of a value.
#[flat]
#[derive(Clone, Copy, Debug, PartialEq)]
enum Notify {
  /// The phone cannot subscribe.
  Never,
  Off,
  On,
}

/// A number that Bluetooth assigns, in the byte order in which it is sent.
type Uuid = [u8; 2];

const GENERIC_ACCESS: Uuid = 0x1800_u16.to_le_bytes();
const DEVICE_NAME: Uuid = 0x2A00_u16.to_le_bytes();
const APPEARANCE: Uuid = 0x2A01_u16.to_le_bytes();
const BATTERY: Uuid = 0x180F_u16.to_le_bytes();
const BATTERY_LEVEL: Uuid = 0x2A19_u16.to_le_bytes();

/// How many bytes a table may take.
const SIZE: usize = 160;
type Memory = [MaybeUninit<Word>; SIZE / size_of::<Word>()];
const MEMORY: Memory = [MaybeUninit::uninit(); SIZE / size_of::<Word>()];

type Gatt = Region<Table, Memory>;

/// The error that the phone gets, with its code in the attribute protocol.
#[derive(Debug, PartialEq)]
enum AttError {
  InvalidHandle = 0x01,
  WriteNotPermitted = 0x03,
  InvalidLength = 0x0D,
  InsufficientResources = 0x11,
  ValueNotAllowed = 0x13,
}

/// What a handle names: a service, or an attribute of a characteristic of a service.
#[derive(Clone, Copy)]
enum Attribute {
  Service(usize),
  Characteristic(usize, usize),
  Value(usize, usize),
  /// The Client Characteristic Configuration descriptor.
  Subscription(usize, usize),
}

impl Table {
  /// The attributes, each with its handle.
  fn attributes(&self) -> impl Iterator<Item = (u16, Attribute)> {
    let attributes = self.services.iter().enumerate().flat_map(|(s, service)| {
      let inner = service.characteristics.iter().enumerate().flat_map(move |(c, it)| {
        let subscription = (it.notify != Notify::Never).then_some(Attribute::Subscription(s, c));
        [Attribute::Characteristic(s, c), Attribute::Value(s, c)].into_iter().chain(subscription)
      });
      iter::once(Attribute::Service(s)).chain(inner)
    });
    (1..).zip(attributes)
  }

  fn attribute(&self, handle: u16) -> Result<Attribute, AttError> {
    let found = self.attributes().find(|(h, _)| *h == handle);
    found.map(|(_, attribute)| attribute).ok_or(AttError::InvalidHandle)
  }

  /// The handle of the value of the first characteristic with this UUID.
  fn find(&self, uuid: Uuid) -> Option<u16> {
    self.attributes().find_map(|(handle, attribute)| match attribute {
      Attribute::Value(s, c) if self.services[s].characteristics[c].uuid == uuid => Some(handle),
      _ => None,
    })
  }

  /// What the phone reads. The declaration of a characteristic is made in `buffer`.
  fn read<'a>(&'a self, handle: u16, buffer: &'a mut [u8; 5]) -> Result<&'a [u8], AttError> {
    Ok(match self.attribute(handle)? {
      Attribute::Service(s) => &self.services[s].uuid,
      Attribute::Characteristic(s, c) => {
        let it = &self.services[s].characteristics[c];
        let (read, write, notify) = (0x02, 0x08, 0x10);
        let properties = read
          | if it.writable { write } else { 0 }
          | if it.notify == Notify::Never { 0 } else { notify };
        let [low, high] = (handle + 1).to_le_bytes();
        *buffer = [properties, low, high, it.uuid[0], it.uuid[1]];
        buffer
      }
      Attribute::Value(s, c) => &self.services[s].characteristics[c].value,
      Attribute::Subscription(s, c) => match self.services[s].characteristics[c].notify {
        Notify::On => &[1, 0],
        Notify::Never | Notify::Off => &[0, 0],
      },
    })
  }
}

fn characteristic(table: &mut Gatt, s: usize, c: usize) -> &mut Edit<'_, Characteristic, Memory> {
  table.edit().services().at(s).characteristics().at(c)
}

/// Writes what the phone sends. A write that is refused changes nothing.
fn write(table: &mut Gatt, handle: u16, bytes: &[u8]) -> Result<(), AttError> {
  match table.attribute(handle)? {
    Attribute::Value(s, c) if table.services[s].characteristics[c].writable => {
      set_value(table, s, c, bytes)
    }
    Attribute::Subscription(s, c) => {
      let notify = match bytes {
        [0, 0] => Notify::Off,
        [1, 0] => Notify::On,
        [_, _] => return Err(AttError::ValueNotAllowed),
        _ => return Err(AttError::InvalidLength),
      };
      characteristic(table, s, c).notify().set(notify);
      Ok(())
    }
    _ => Err(AttError::WriteNotPermitted),
  }
}

/// Writes a value over the old one, or where the table ends if it is longer.
fn set_value(table: &mut Gatt, s: usize, c: usize, bytes: &[u8]) -> Result<(), AttError> {
  let value = characteristic(table, s, c).value();
  if bytes.len() <= value.len() {
    value.truncate(bytes.len());
    value.copy_from_slice(bytes);
    return Ok(());
  }
  // A list takes two offsets and its elements (see "Size" of `Near`), here aligned to 2.
  let need = 1 + 2 * size_of::<i16>() + bytes.len();
  if table.byte_len() + need > SIZE {
    // In the copy, the old value is an empty list, which still takes its two offsets.
    let mut copy = table.clone();
    characteristic(&mut copy, s, c).value().truncate(0);
    let copy = Region::new_in(&*copy, MEMORY);
    if copy.byte_len() + need > SIZE {
      return Err(AttError::InsufficientResources);
    }
    *table = copy;
  }
  characteristic(table, s, c).value().set(bytes);
  Ok(())
}

/// The table of a device that starts for the first time.
fn first_table() -> Gatt {
  let name = Characteristic::new(DEVICE_NAME, true, Notify::Never, *b"Lamp");
  let unknown = Characteristic::new(APPEARANCE, false, Notify::Never, [0, 0]);
  let level = Characteristic::new(BATTERY_LEVEL, false, Notify::Off, [100]);
  let access = Service::new(GENERIC_ACCESS, (name, unknown));
  Region::new_in(Table::new((access, Service::new(BATTERY, [level]))), MEMORY)
}

/// Copies the table to the flash, without the bytes that its edits left behind.
fn save(table: &Gatt, flash: &mut [u8; SIZE]) {
  let compact = Region::new_in(&**table, MEMORY);
  let bytes = compact.as_bytes().expect("the bytes of a copy are initialized");
  flash[..bytes.len()].copy_from_slice(bytes);
}

/// The table that the flash holds. The bytes after it do not matter.
fn load(flash: &[u8; SIZE]) -> Gatt {
  Region::from_bytes_in(flash, MEMORY).unwrap_or_else(|_| first_table())
}

fn main() {
  // Erased flash holds no table, so the device starts with the first one.
  let mut flash = [0xFF; SIZE];
  let mut table = load(&flash);
  assert_eq!(*table, *first_table());

  // The phone reads what the device offers.
  let mut buffer = [0; 5];
  let handles = table.attributes().map(|(handle, _)| handle);
  for handle in handles {
    println!("{handle}: {:02X?}", table.read(handle, &mut buffer));
  }
  let name = table.find(DEVICE_NAME).unwrap();
  let level = table.find(BATTERY_LEVEL).unwrap();
  assert_eq!((name, level), (3, 8));
  assert_eq!(table.read(level - 1, &mut buffer), Ok(&[0x12, 8, 0, 0x19, 0x2A][..]));

  // It subscribes to the level of the battery, and renames the device a few times.
  assert_eq!(write(&mut table, level, &[1]), Err(AttError::WriteNotPermitted));
  assert_eq!(write(&mut table, level + 1, &[2, 0]), Err(AttError::ValueNotAllowed));
  assert_eq!(write(&mut table, level + 1, &[1, 0]), Ok(()));
  assert_eq!(write(&mut table, level + 2, &[1]), Err(AttError::InvalidHandle));
  for len in [40, 70, 20, 80, 3] {
    let text = &[b'x'; SIZE][..len];
    assert_eq!(write(&mut table, name, text), Ok(()));
    assert_eq!(table.read(name, &mut buffer), Ok(text));
  }
  assert_eq!(write(&mut table, name, &[0; SIZE]), Err(AttError::InsufficientResources));
  assert_eq!(table.read(name, &mut buffer), Ok(&b"xxx"[..]));

  // The level changes in place, and takes no new bytes.
  let size = table.byte_len();
  let battery = characteristic(&mut table, 1, 0);
  battery.value()[0] = 80;
  if battery.notify == Notify::On {
    println!("notify {level}: {:02X?}", &*battery.value);
  }
  assert_eq!(table.byte_len(), size);

  // The device restarts.
  save(&table, &mut flash);
  let loaded = load(&flash);
  assert_eq!(*loaded, *table);
  assert_eq!(loaded.read(level + 1, &mut buffer), Ok(&[1, 0][..]));
}
